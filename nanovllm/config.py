# 标准库：用来做路径存在性检查（os.path.isdir）
import os
# 标准库：用 @dataclass 自动生成 __init__/__repr__/__eq__
from dataclasses import dataclass
# HuggingFace：根据模型名/路径自动读取 config.json 得到模型配置对象
from transformers import AutoConfig


# 装饰器：生成数据类；slots=True 禁止动态加属性、省内存、属性访问略快
@dataclass(slots=True)
# 推理引擎的全局配置容器，LLMEngine.__init__ 里过滤 kwargs 后实例化它
class Config:
    # 必填：本地模型目录路径（assert 要求必须是已存在的目录）
    model: str
    # 单次调度（一个 step）最多处理的 token 总数预算，prefill 阶段的主要约束
    max_num_batched_tokens: int = 16384
    # 单次调度最多同时处理的序列数，控制 batch 大小上限
    max_num_seqs: int = 512
    # 允许的最大序列长度（prompt+生成）；__post_init__ 里会被 clamp 到模型上限
    max_model_len: int = 4096
    # 规划使用的显存比例，ModelRunner 据此算 KV cache 可用显存
    gpu_memory_utilization: float = 0.9
    # 张量并行卡数；1 表示单卡，>1 时 __init__ 会 spawn 子进程
    tensor_parallel_size: int = 1
    # True 关闭 CUDA Graph 走 eager，调试用；False 会 capture_cudagraph
    enforce_eager: bool = False
    # 占位字段，不是用户输入：运行时由 __post_init__ 用 model 路径加载并覆盖。
    # 不同模型（Qwen3/Llama/...）的配置类字段不同（层数、头数、KV 头数、
    # 位置编码上限等），引擎不能写死字段，只能持有一个通用的 AutoConfig 对象，
    # 用到哪个字段就按 HuggingFace 命名约定去取。
    hf_config: AutoConfig | None = None
    # 结束符 token id；LLMEngine.__init__ 里用 tokenizer.eos_token_id 覆盖
    eos: int = -1
    # PagedAttention 的物理块大小（每块容纳的 token 数），必须是 256 的倍数
    kvcache_block_size: int = 256
    # KV cache 总块数；-1 表示未定，由 ModelRunner 按显存预算算出来
    num_kvcache_blocks: int = -1

    # dataclass 在自动 __init__ 末尾自动调用，用来做校验和派生字段填充
    def __post_init__(self):
        # 校验 model 必须是本地已存在目录，避免传错路径到后面才炸
        assert os.path.isdir(self.model)
        # 块大小必须是 256 的整数倍（flash-attn/对齐要求）
        assert self.kvcache_block_size % 256 == 0
        # 张量并行卡数限制在 1~8，防止非法配置
        assert 1 <= self.tensor_parallel_size <= 8
        # 派生字段：用 model 路径加载模型自带的 config.json，按 model_type 返回对应
        # 配置类（Qwen3Config/LlamaConfig...），覆盖占位的 None；后续 ModelRunner
        # 要从中取 num_hidden_layers、hidden_size、num_key_value_heads 等算 KV cache
        self.hf_config = AutoConfig.from_pretrained(self.model)
        # 用户设的长度不能超过模型支持的上限，取较小值；只有加载完配置才知道上限
        self.max_model_len = min(self.max_model_len, self.hf_config.max_position_embeddings)