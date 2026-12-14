# 标准库：双端队列，free_block_ids 需要从左侧取、右侧还
from collections import deque
# 第三方：xxhash 的 64 位哈希，用于 prefix cache 的块内容哈希
import xxhash
# 第三方：numpy，把 token_ids 转成字节做哈希输入
import numpy as np

# 序列对象，BlockManager 的输入
from nanovllm.engine.sequence import Sequence


# 物理块的元数据：块 id、引用计数、内容哈希、块内 token 列表
class Block:

    # 每个块一个 Block 对象，初始 ref_count=0、hash=-1、token_ids 空
    def __init__(self, block_id):
        self.block_id = block_id          # 物理块 id，0..num_blocks-1
        self.ref_count = 0                # 引用计数：多少个序列共享这个块
        self.hash = -1                    # 内容哈希，-1 表示未登记/已失效
        self.token_ids = []               # 这个块当前装的 token 列表（用于哈希校验）

    # 登记块的内容哈希和 token 列表，hash_blocks 里调用
    def update(self, hash: int, token_ids: list[int]):
        self.hash = hash                  # 写入新哈希
        self.token_ids = token_ids        # 写入块内 token，后续命中校验用

    # 重置块状态：准备被重新占用。注意 ref_count 置 1 表示“即将被一个序列占用”
    def reset(self):
        self.ref_count = 1                # 重置后默认被一个序列引用
        self.hash = -1                    # 清空哈希，旧登记已删除
        self.token_ids = []               # 清空 token 列表


# 块管理器：PagedAttention 的物理块分配、回收、前缀缓存
class BlockManager:

    # num_blocks 是 KV cache 池总块数；block_size 是单块能装的 token 数
    def __init__(self, num_blocks: int, block_size: int):
        self.block_size = block_size
        # 所有物理块的元数据对象
        self.blocks: list[Block] = [Block(i) for i in range(num_blocks)]
        # 前缀缓存：内容哈希 → 物理块 id
        self.hash_to_block_id: dict[int, int] = dict()
        # 空闲块 id 队列，初始全部空闲
        self.free_block_ids: deque[int] = deque(range(num_blocks))
        # 已占用块 id 集合
        self.used_block_ids: set[int] = set()

    # 计算一个块内容的哈希；prefix 是前一个块的哈希，用于链式哈希（前缀链）
    @classmethod
    def compute_hash(cls, token_ids: list[int], prefix: int = -1):
        h = xxhash.xxh64()                                # 创建 64 位 xxhash
        if prefix != -1:                                  # 有前缀哈希时一起混入
            h.update(prefix.to_bytes(8, "little"))        # 前缀哈希按 8 字节小端写入
        h.update(np.array(token_ids).tobytes())           # 块内 token 转字节写入
        return h.intdigest()                              # 返回 64 位整数哈希

    # 从 free 队列取一个块，清成干净状态并标记 used，返回 block_id
    def _allocate_block(self) -> int:
        block_id = self.free_block_ids.popleft()          # 从空闲队列左侧取一个块
        block = self.blocks[block_id]
        assert block.ref_count == 0                       # 空闲块引用计数必须为 0
        # 如果块上有旧 hash 登记，删掉它，防止脏映射被命中
        if block.hash != -1 and self.hash_to_block_id.get(block.hash) == block_id:
            del self.hash_to_block_id[block.hash]
        block.reset()                                     # ref_count=1、hash=-1、token_ids=[]
        self.used_block_ids.add(block_id)                 # 加入已占用集合
        return block_id

    # 释放一个块：从 used 移除、放回 free 队列右侧
    def _deallocate_block(self, block_id: int):
        assert self.blocks[block_id].ref_count == 0       # 只有引用计数归零才能释放
        self.used_block_ids.remove(block_id)              # 从 used 移除
        self.free_block_ids.append(block_id)              # 放回 free 右侧

    # 估算：这个序列能否分配块？返回 prefix cache 命中的块数，-1 表示 free 块不够
    def can_allocate(self, seq: Sequence) -> int:
        h = -1                                            # 链式哈希的前缀，初始 -1
        num_cached_blocks = 0                             # 命中块计数
        num_new_blocks = seq.num_blocks                   # 默认全部需要新块
        # 只遍历“满块”（num_blocks-1 个），最后一块不满不参与前缀命中
        for i in range(seq.num_blocks - 1):
            token_ids = seq.block(i)                      # 取第 i 个逻辑块的 token 切片
            h = self.compute_hash(token_ids, h)           # 链式哈希：混入前一块哈希
            block_id = self.hash_to_block_id.get(h, -1)   # 查哈希表
            # 没命中，或命中但块内 token 与当前不一致（哈希碰撞防护）→ 停止命中
            if block_id == -1 or self.blocks[block_id].token_ids != token_ids:
                break
            num_cached_blocks += 1                        # 命中块数 +1
            # 如果命中的块已在 used 里（活跃共享），不需要新块，num_new_blocks 减 1
            if block_id in self.used_block_ids:
                num_new_blocks -= 1
        # free 块不够覆盖“需要新分配的块数” → 返回 -1 表示不能分配
        if len(self.free_block_ids) < num_new_blocks:
            return -1
        return num_cached_blocks                          # 返回命中块数

    # 真正分配：先处理命中块（共享或重新激活），再为剩余逻辑块分配新块
    def allocate(self, seq: Sequence, num_cached_blocks: int):
        assert not seq.block_table                        # 只能对未分配过的序列调用
        h = -1
        # 前 num_cached_blocks 个块是命中块，逐个处理
        for i in range(num_cached_blocks):
            token_ids = seq.block(i)
            h = self.compute_hash(token_ids, h)           # 重算链式哈希，定位命中块
            block_id = self.hash_to_block_id[h]
            block = self.blocks[block_id]
            # 命中块已在 used：只加引用计数，纯共享，不动 free/hash
            if block_id in self.used_block_ids:
                block.ref_count += 1
            else:
                # 命中块被 free 过、不在 used：重新激活
                block.ref_count = 1
                self.free_block_ids.remove(block_id)      # 从 free 队列拿走
                self.used_block_ids.add(block_id)         # 加入 used
            seq.block_table.append(block_id)              # 记录逻辑块 → 物理块映射
        # 剩余逻辑块（未命中）逐个分配新块
        for i in range(num_cached_blocks, seq.num_blocks):
            seq.block_table.append(self._allocate_block())
        # 命中块覆盖的 token 数记入 num_cached_tokens，prefill 可跳过这部分
        seq.num_cached_tokens = num_cached_blocks * self.block_size

    # 释放序列占的全部块：逆序逐个减引用计数，归零则放回 free
    def deallocate(self, seq: Sequence):
        for block_id in reversed(seq.block_table):        # 逆序释放
            block = self.blocks[block_id]
            block.ref_count -= 1                          # 引用计数减一
            if block.ref_count == 0:                      # 归零才真正释放
                self._deallocate_block(block_id)
        seq.num_cached_tokens = 0                         # 清空缓存计数
        seq.block_table.clear()                           # 清空块表

    # decode 前判断：能否为 seq 追加 1 个 token 的 KV？
    def can_append(self, seq: Sequence) -> bool:
        # 只有当 len(seq) % block_size == 1 时才需要新块（刚好跨块边界）
        # 否则追加的 token 落在最后一个未满块里，不需要新块
        return len(self.free_block_ids) >= (len(seq) % self.block_size == 1)

    # decode 时真正追加：跨块边界才分配新块
    def may_append(self, seq: Sequence):
        if len(seq) % self.block_size == 1:
            seq.block_table.append(self._allocate_block())

    # 把本轮算完的满块登记进 prefix cache（写哈希表）
    def hash_blocks(self, seq: Sequence):
        # 起始块：已缓存 token 数除以块大小
        start = seq.num_cached_tokens // self.block_size
        # 结束块：已缓存 + 本次调度 除以块大小（只哈希满块）
        end = (seq.num_cached_tokens + seq.num_scheduled_tokens) // self.block_size
        if start == end:                                  # 没有新的满块要登记，直接返回
            return
        # 链式哈希前缀：取前一个块的 hash，没有前一块则 -1
        h = self.blocks[seq.block_table[start - 1]].hash if start > 0 else -1
        for i in range(start, end):
            block = self.blocks[seq.block_table[i]]
            token_ids = seq.block(i)                      # 第 i 个逻辑块的 token 切片
            h = self.compute_hash(token_ids, h)           # 链式哈希
            block.update(h, token_ids)                    # 块元数据登记 hash 和 token
            self.hash_to_block_id[h] = block.block_id     # 哈希表登记：hash → 块 id