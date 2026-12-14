# 标准库：浅拷贝 token 列表。token_ids 是 list[int]，元素不可变，
# 浅拷贝已能隔离“外部改列表结构/改槽位指向”对 Sequence 内部的影响，无需 deepcopy
from copy import copy
# 标准库：枚举 + 自动编号，定义序列的三种状态
from enum import Enum, auto
# 标准库：无限计数器，给每个 Sequence 分配全局自增 seq_id
from itertools import count

# 请求级采样参数，Sequence 创建时从中取 temperature/max_tokens/ignore_eos
from nanovllm.sampling_params import SamplingParams


# 序列状态枚举：WAITING 在等待队列、RUNNING 在运行队列、FINISHED 已结束
class SequenceStatus(Enum):
    WAITING = auto()   # 刚加入、还没被调度过（或 prefill 未完成）
    RUNNING = auto()   # 正在逐 token decode
    FINISHED = auto()  # 遇到 eos 或达到 max_tokens/max_model_len，已回收


# 一个推理请求的完整状态：prompt、已生成 token、block 映射、采样配置都在这里
class Sequence:
    # 类级块大小，LLMEngine.__init__ 里会被设为 config.kvcache_block_size
    block_size = 256
    # 类级无限计数器，所有 Sequence 共享，next() 得到全局唯一 seq_id
    counter = count()

    # token_ids 是 prompt 的 token 列表；sampling_params 默认空对象，实际由 add_request 传入
    def __init__(self, token_ids: list[int], sampling_params = SamplingParams()):
        # 全局唯一 ID，generate 最后按它排序输出
        self.seq_id = next(Sequence.counter)
        # 初始状态：等待调度
        self.status = SequenceStatus.WAITING
        # 浅拷贝 prompt token，后续 append_token 只改自己的 list，不污染调用方的列表
        self.token_ids = copy(token_ids)
        # 最后一个 token，decode 阶段每步输入就是它
        self.last_token = token_ids[-1]
        # 当前总 token 数（prompt + 已生成）
        self.num_tokens = len(self.token_ids)
        # prompt 长度，用来区分 prompt 部分和 completion 部分
        self.num_prompt_tokens = len(token_ids)
        # 已被 prefix cache 命中的 token 数，prefill 时可跳过这部分计算
        self.num_cached_tokens = 0
        # 本次调度分配到的 token 数，prefill 时可能小于 prompt 长度（分块 prefill）
        self.num_scheduled_tokens = 0
        # 是否处于 prefill 阶段；decode 阶段置 False
        self.is_prefill = True
        # 逻辑块到物理块的映射表，由 BlockManager.allocate 填充
        self.block_table = []
        # 从 SamplingParams 拷贝过来的采样配置，序列独立持有，不共享引用
        self.temperature = sampling_params.temperature
        self.max_tokens = sampling_params.max_tokens
        self.ignore_eos = sampling_params.ignore_eos

    # 让 len(seq) 返回当前总 token 数
    def __len__(self):
        return self.num_tokens

    # 让 seq[i] 访问 token_ids[i]，方便按索引取 token
    def __getitem__(self, key):
        return self.token_ids[key]

    # 是否已结束，scheduler 回收序列时用
    @property
    def is_finished(self):
        return self.status == SequenceStatus.FINISHED

    # 已生成的 token 数（不含 prompt）
    @property
    def num_completion_tokens(self):
        return self.num_tokens - self.num_prompt_tokens

    # prompt 部分的 token 列表，prefill 时用
    @property
    def prompt_token_ids(self):
        return self.token_ids[:self.num_prompt_tokens]

    # 生成部分的 token 列表，generate 最后 decode 这段
    @property
    def completion_token_ids(self):
        return self.token_ids[self.num_prompt_tokens:]

    # 当前需要多少个物理块：向上取整，不足一块也占一块
    @property
    def num_blocks(self):
        return (self.num_tokens + self.block_size - 1) // self.block_size

    # 最后一个块里实际有多少 token，block 未满时用于 attention mask 和写入偏移
    @property
    def last_block_num_tokens(self):
        return self.num_tokens - (self.num_blocks - 1) * self.block_size

    # 取第 i 个逻辑块对应的 token 切片，i 从 0 开始
    def block(self, i):
        assert 0 <= i < self.num_blocks
        return self.token_ids[i*self.block_size: (i+1)*self.block_size]

    # decode 每步调用：追加一个新 token，更新 last_token 和总数
    def append_token(self, token_id: int):
        self.token_ids.append(token_id)
        self.last_token = token_id
        self.num_tokens += 1

    # 序列化：多进程通信时把 Sequence 打包成元组传给 worker。
    # prefill 阶段 worker 需要完整 prompt，所以传 token_ids；
    # decode 阶段每步只需最后一个 token，传 last_token 整数即可，传输量与序列长度无关
    def __getstate__(self):
        last_state = self.last_token if not self.is_prefill else self.token_ids
        return (self.num_tokens, self.num_prompt_tokens, self.num_cached_tokens, self.num_scheduled_tokens, self.block_table, last_state)

    # 反序列化：worker 侧还原 Sequence，根据 last_state 类型判断是 prefill 还是 decode
    def __setstate__(self, state):
        self.num_tokens, self.num_prompt_tokens, self.num_cached_tokens, self.num_scheduled_tokens, self.block_table, last_state = state
        # last_state 是 list 说明是 prefill，还原完整 token_ids
        if isinstance(last_state, list):
            self.token_ids = last_state
            self.last_token = self.token_ids[-1]
        # last_state 是 int 说明是 decode，只需要 last_token，token_ids 留空省内存
        else:
            self.token_ids = []
            self.last_token = last_state