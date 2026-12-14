# 标准库：双端队列，waiting/running 需要频繁在两端 O(1) 操作
from collections import deque

# 引擎级配置：max_num_seqs、max_num_batched_tokens、eos、kvcache_block_size、num_kvcache_blocks
from nanovllm.config import Config
# 序列对象与状态枚举：WAITING / RUNNING / FINISHED
from nanovllm.engine.sequence import Sequence, SequenceStatus
# 块管理器：负责 PagedAttention 的物理块分配、回收、前缀缓存
from nanovllm.engine.block_manager import BlockManager


# 调度器：决定每轮 step 算哪些序列、算多少 token，并管理块资源
class Scheduler:

    # 从 Config 抄入调度约束，初始化 BlockManager 和两个队列
    def __init__(self, config: Config):
        # 单轮最多同时处理的序列数
        self.max_num_seqs = config.max_num_seqs
        # 单轮最多处理的 token 总数预算，prefill 阶段的主要约束
        self.max_num_batched_tokens = config.max_num_batched_tokens
        # 结束符 id，postprocess 判断序列是否结束用
        self.eos = config.eos
        # 物理块大小，算“一个序列需要多少块”时用
        self.block_size = config.kvcache_block_size
        # 块管理器：num_kvcache_blocks 是 KV cache 池总块数，kvcache_block_size 是单块 token 数
        self.block_manager = BlockManager(config.num_kvcache_blocks, config.kvcache_block_size)
        # 等待 prefill 的序列（新请求、分块 prefill 未完成、被 preempt 打回的）
        self.waiting: deque[Sequence] = deque()
        # prefill 已完成、正在 decode 的序列
        self.running: deque[Sequence] = deque()

    # 两个队列都空，表示所有请求处理完毕，generate 的 while 循环据此退出
    def is_finished(self):
        return not self.waiting and not self.running

    # 新请求入队：从 waiting 尾部进入，FIFO 保证先到先 prefill
    def add(self, seq: Sequence):
        self.waiting.append(seq)

    # 核心调度：返回 (本轮要执行的序列列表, 是否 prefill)
    # 二选一：prefill 段选中序列就提前返回 True，否则走 decode 段返回 False
    def schedule(self) -> tuple[list[Sequence], bool]:
        # 本轮选中的序列
        scheduled_seqs = []
        # 本轮已分配的 token 数，用于扣减 max_num_batched_tokens 预算
        num_batched_tokens = 0

        # ===== prefill 段：优先处理 waiting 队列 =====
        # 条件：waiting 非空，且本轮已选序列数没到 max_num_seqs
        while self.waiting and len(scheduled_seqs) < self.max_num_seqs:
            # 只看队首，不取出；只有 prefill 完成才 popleft
            seq = self.waiting[0]
            # 本轮剩余 token 预算
            remaining = self.max_num_batched_tokens - num_batched_tokens
            # 预算用完，本轮不再选新序列
            if remaining == 0:
                break
            # 如果这个序列还没分配过块（首次 prefill 或 preempt 后被释放）
            if not seq.block_table:
                # 问 BlockManager 能否分配；返回 prefix cache 命中的块数，-1 表示块不够
                num_cached_blocks = self.block_manager.can_allocate(seq)
                # 队首都分配不到块，说明 free_blocks 见底，直接结束 prefill 段
                if num_cached_blocks == -1:
                    break
                # 本次需要算的 token = 总 token - 命中块覆盖的 token（命中部分复用，不算）
                num_tokens = seq.num_tokens - num_cached_blocks * self.block_size
            else:
                # 已分配过块：分块 prefill 的中间状态，算还没缓存的部分
                num_tokens = seq.num_tokens - seq.num_cached_tokens
            # 需要的 token 超过剩余预算，且本轮已选了别的序列 → 不拆它，结束 prefill 段
            # 只有 scheduled_seqs 为空（本轮第一个序列）才允许分块 prefill
            if remaining < num_tokens and scheduled_seqs:  # only allow chunked prefill for the first seq
                break
            # 首次 prefill：真正分配物理块，num_cached_blocks 告诉 BlockManager 哪些块可复用
            if not seq.block_table:
                self.block_manager.allocate(seq, num_cached_blocks)
            # 本次实际算多少 token：预算够就全算，不够就只算 remaining（分块 prefill）
            seq.num_scheduled_tokens = min(num_tokens, remaining)
            # 记账：本轮已分配 token 数增加
            num_batched_tokens += seq.num_scheduled_tokens
            # 已缓存 + 本次调度 == 总 token，说明 prompt 全部算完
            if seq.num_cached_tokens + seq.num_scheduled_tokens == seq.num_tokens:
                # 状态迁移：WAITING → RUNNING，从 waiting 移到 running
                seq.status = SequenceStatus.RUNNING
                self.waiting.popleft()
                self.running.append(seq)
            # 无论是否完成，本轮要执行的序列都加入返回列表
            scheduled_seqs.append(seq)

        # prefill 段选到了序列，返回 (列表, True)，True 表示这批是 prefill
        # 提前返回意味着本轮不会执行 decode 段
        if scheduled_seqs:
            return scheduled_seqs, True

        # ===== decode 段：prefill 段一个都没选到时才执行 =====
        # 条件：running 非空，且本轮已选序列数没到 max_num_seqs
        while self.running and len(scheduled_seqs) < self.max_num_seqs:
            # 从 running 队首取出一个序列（直接取出，不像 prefill 段只看不取）
            seq = self.running.popleft()
            # 内层循环：问 BlockManager 这个序列能否再追加 1 个 token 的 KV
            while not self.block_manager.can_append(seq):
                # 不能追加，块不够，需要抢占一个序列腾地方
                if self.running:
                    # 优先抢占 running 队尾：它 decode 步数最少、KV 最少、重算代价最小
                    self.preempt(self.running.pop())
                else:
                    # running 已空，只能抢占当前 seq 自己
                    self.preempt(seq)
                    break
            else:
                # while 正常结束（can_append 返回 True），说明能追加
                # decode 每步只算 1 个 token
                seq.num_scheduled_tokens = 1
                # 标记进入 decode 阶段，__getstate__ 据此只传 last_token
                seq.is_prefill = False
                # 真正为这个新 token 预留/写入块，可能触发分配新块
                self.block_manager.may_append(seq)
                # 加入本轮执行列表
                scheduled_seqs.append(seq)
        # decode 段至少应选到一个序列，否则说明逻辑有问题
        assert scheduled_seqs
        # 把本轮选中的 decode 序列按原顺序放回 running 队首
        # reversed + extendleft 是“按顺序插到队首”的标准写法
        self.running.extendleft(reversed(scheduled_seqs))
        return scheduled_seqs, False

    # 抢占：块不够时把某个序列打回 waiting，释放它的块给当前序列用
    def preempt(self, seq: Sequence):
        # 状态回退到等待
        seq.status = SequenceStatus.WAITING
        # 标记需要重新 prefill（KV 被释放，要重算）
        seq.is_prefill = True
        # 释放它占的全部物理块，归还 free_blocks
        self.block_manager.deallocate(seq)
        # 插到 waiting 队首，下一轮优先被重新 prefill，避免饿死
        self.waiting.appendleft(seq)

    # 每轮模型跑完 forward 后的收尾：兑现缓存计数、append token、判断结束、回收块
    def postprocess(self, seqs: list[Sequence], token_ids: list[int], is_prefill: bool):
        # seqs：本轮调度的序列；token_ids：模型为每个序列新采样出的 token
        for seq, token_id in zip(seqs, token_ids):
            # 把已算完的满块做哈希登记进 prefix cache，供后续请求复用
            self.block_manager.hash_blocks(seq)
            # 兑现：本次实际算的 token 已进 KV cache，累加到 num_cached_tokens
            seq.num_cached_tokens += seq.num_scheduled_tokens
            # 清零，下一轮 schedule 重新赋值
            seq.num_scheduled_tokens = 0
            # 分块 prefill 未完成：本轮模型输出基于不完整上下文，不可信，丢弃不 append
            if is_prefill and seq.num_cached_tokens < seq.num_tokens:
                continue
            # prefill 全部完成或 decode 阶段：模型输出的 token 是有效生成结果
            seq.append_token(token_id)
            # 结束条件：遇到 eos（且没设 ignore_eos）或已生成数达到 max_tokens
            if (not seq.ignore_eos and token_id == self.eos) or seq.num_completion_tokens == seq.max_tokens:
                # 标记结束
                seq.status = SequenceStatus.FINISHED
                # 释放它占的全部物理块，归还 free_blocks（生命周期结束的永久回收）
                self.block_manager.deallocate(seq)
                # 从 running 队列移除，is_finished 才能最终返回 True
                self.running.remove(seq)