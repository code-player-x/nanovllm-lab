# 标准库：用 @dataclass 自动生成 __init__/__repr__/__eq__
from dataclasses import dataclass


# 装饰器：生成数据类；slots=True 禁止动态加属性、省内存、属性访问略快
@dataclass(slots=True)
# 每个请求的采样参数容器；一个 Sequence 持有一个，控制怎么采样和何时停止
class SamplingParams:
    # 温度：越大越随机；必须 > 0，不支持 temperature=0 的贪心采样（见 __post_init__）
    temperature: float = 1.0
    # 每个请求最多生成的 token 数（不含 prompt），到上限就停
    max_tokens: int = 64
    # 是否忽略 eos：False 时遇到 eos 提前停止；True 时无视 eos，一直生成到 max_tokens
    ignore_eos: bool = False

    # dataclass 在自动 __init__ 末尾自动调用，用来做参数校验
    def __post_init__(self):
        # 禁止 temperature=0：nano-vLLM 的采样实现不支持贪心路径，
        # 用一个极小正数阈值 1e-10 拦住 0 和负数，fail-fast 并给出明确报错
        assert self.temperature > 1e-10, "greedy sampling is not permitted"