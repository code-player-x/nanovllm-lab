# 标准库：注册进程退出时的清理函数，保证 worker 子进程被 join
import atexit
# 标准库：取 dataclass 的字段列表，用于过滤用户传入的 kwargs
from dataclasses import fields
# 标准库：高精度计时器，算 prefill/decode 吞吐
from time import perf_counter
# 第三方：进度条，generate 里展示生成进度和吞吐
from tqdm.auto import tqdm
# 第三方：HuggingFace tokenizer，prompt 编码和输出解码
from transformers import AutoTokenizer
# 第三方：PyTorch 多进程模块，spawn 子进程跑 ModelRunner
import torch.multiprocessing as mp

# 引擎级配置：model、max_num_seqs、tensor_parallel_size 等
from nanovllm.config import Config
# 请求级采样参数：temperature、max_tokens、ignore_eos
from nanovllm.sampling_params import SamplingParams
# 序列对象，add_request 里创建
from nanovllm.engine.sequence import Sequence
# 调度器，管理 waiting/running 队列和 BlockManager
from nanovllm.engine.scheduler import Scheduler
# 模型执行器，rank 0 在主进程、rank 1..N-1 在子进程
from nanovllm.engine.model_runner import ModelRunner


# 推理引擎：编排 tokenize → 调度 → 模型执行 → detokenize 的完整闭环
class LLMEngine:

    # model 是本地模型目录；kwargs 里只保留 Config 认识的字段
    def __init__(self, model, **kwargs):
        # 取 Config 所有字段名，用于过滤未知 kwargs,忽略 Config 不认识的参数，避免 dataclass 初始化报 TypeError
        config_fields = {field.name for field in fields(Config)}
        # 只保留 Config 字段的 kwargs，忽略用户传的多余参数
        config_kwargs = {k: v for k, v in kwargs.items() if k in config_fields}
        # 实例化 Config，触发 __post_init__ 校验并加载 hf_config
        config = Config(model, **config_kwargs)
        # 把块大小写到 Sequence 类属性，所有序列共享
        Sequence.block_size = config.kvcache_block_size
        # 子进程句柄列表，exit 时 join 用
        self.ps = []
        # 每个子进程对应一个 Event，rank 0 写共享内存后逐个 set 唤醒
        self.events = []
        # spawn 上下文：子进程是全新解释器，不继承父进程状态，CUDA 多卡更安全
        ctx = mp.get_context("spawn")
        # 按 tensor_parallel_size 拉起 rank 1..N-1 的子进程
        for i in range(1, config.tensor_parallel_size):
            # 每个 worker 一个 Event，用于进程间同步
            event = ctx.Event()
            # 子进程入口是 ModelRunner，参数 (config, rank, event)
            process = ctx.Process(target=ModelRunner, args=(config, i, event))
            # 启动子进程；子进程在独立解释器里执行 ModelRunner.__init__
            process.start()
            # 保存进程句柄
            self.ps.append(process)
            # 保存 event，rank 0 后续 write_shm 时遍历 set
            self.events.append(event)
        # rank 0 的 ModelRunner 在主进程内构造，拿到全部 events 列表
        self.model_runner = ModelRunner(config, 0, self.events)
        # 加载 tokenizer，用于 add_request 编码和 generate 最后解码
        self.tokenizer = AutoTokenizer.from_pretrained(config.model, use_fast=True)
        # 用 tokenizer 的 eos_token_id 覆盖 config.eos，供 scheduler 判断结束
        config.eos = self.tokenizer.eos_token_id
        # 构造调度器，读 config 里的 eos、max_num_seqs、num_kvcache_blocks 等
        self.scheduler = Scheduler(config)
        # 注册退出清理函数，解释器正常退出时自动执行
        atexit.register(self.exit)

    # 退出清理：通知 worker 收工、释放 rank 0、join 所有子进程
    def exit(self):
        # 通过 call 把 "exit" 命令发给 ModelRunner，让它跳出循环
        self.model_runner.call("exit")
        # 释放 rank 0 的 ModelRunner 对象
        del self.model_runner
        # 等所有子进程真正结束并回收，避免僵尸进程
        for p in self.ps:
            p.join()

    # 添加一个请求：tokenize prompt、建 Sequence、塞进 scheduler.waiting
    def add_request(self, prompt: str | list[int], sampling_params: SamplingParams):
        # 如果 prompt 是字符串，tokenize 成 token id 列表
        if isinstance(prompt, str):
            prompt = self.tokenizer.encode(prompt)
        # 建 Sequence 对象，拷贝 token_ids、绑定采样参数
        seq = Sequence(prompt, sampling_params)
        # 加入 scheduler 的 waiting 队列，等待 prefill
        self.scheduler.add(seq)

    # 单步执行：调度 → 模型跑 forward → 后处理 → 收集完成的序列
    def step(self):
        # 调度本轮要执行的序列，is_prefill 表示这批是 prefill 还是 decode
        seqs, is_prefill = self.scheduler.schedule()
        # 统计本轮 token 数：prefill 用正数（token 总数），decode 用负数（-序列数）
        num_tokens = sum(seq.num_scheduled_tokens for seq in seqs) if is_prefill else -len(seqs)
        # 调 ModelRunner 跑 forward 并采样，返回每个序列新生成的 token id
        token_ids = self.model_runner.call("run", seqs, is_prefill)
        # 后处理：更新缓存计数、append token、判断结束、回收块
        self.scheduler.postprocess(seqs, token_ids, is_prefill)
        # 收集本轮刚完成的序列：(seq_id, completion_token_ids)
        outputs = [(seq.seq_id, seq.completion_token_ids) for seq in seqs if seq.is_finished]
        # 返回完成序列和本轮 token 数（num_tokens 的正负号区分 prefill/decode）
        return outputs, num_tokens

    # 所有请求是否处理完：scheduler 的 waiting 和 running 都空
    def is_finished(self):
        return self.scheduler.is_finished()

    # 批量生成入口：支持单个或列表 sampling_params，返回按请求顺序排列的结果
    def generate(
        self,
        prompts: list[str] | list[list[int]],
        sampling_params: SamplingParams | list[SamplingParams],
        use_tqdm: bool = True,
    ) -> list[str]:
        # 创建进度条，总数是 prompt 数量
        pbar = tqdm(total=len(prompts), desc="Generating", dynamic_ncols=True, disable=not use_tqdm)
        # 如果传的是单个 SamplingParams，广播成和 prompts 等长的列表
        if not isinstance(sampling_params, list):
            sampling_params = [sampling_params] * len(prompts)
        # 逐个请求入队：tokenize、建 Sequence、塞进 waiting
        for prompt, sp in zip(prompts, sampling_params):
            self.add_request(prompt, sp)
        # 完成的序列结果字典：key=seq_id，value=completion_token_ids
        outputs = {}
        # 吞吐统计初值：prefill 和 decode 各一个
        prefill_throughput = decode_throughput = 0.
        # 主循环：直到 scheduler 两个队列都空
        while not self.is_finished():
            # 记录 step 开始时间，算吞吐用
            t = perf_counter()
            # 执行一步，拿到本轮完成的序列和 token 数
            output, num_tokens = self.step()
            # num_tokens > 0 表示本轮是 prefill，算 prefill 吞吐（token 数 / 耗时）
            if num_tokens > 0:
                prefill_throughput = num_tokens / (perf_counter() - t)
            # 否则是 decode，-num_tokens 是序列数，算 decode 吞吐（序列数 / 耗时）
            else:
                decode_throughput = -num_tokens / (perf_counter() - t)
            # 更新进度条后缀，显示当前吞吐
            pbar.set_postfix({
                "Prefill": f"{int(prefill_throughput)}tok/s",
                "Decode": f"{int(decode_throughput)}tok/s",
            })
            # 本轮完成的序列收进字典，更新进度条
            for seq_id, token_ids in output:
                outputs[seq_id] = token_ids
                pbar.update(1)
        # 关闭进度条
        pbar.close()
        # 按 seq_id 升序排列，还原请求提交顺序（seq_id 按提交顺序分配）
        outputs = [outputs[seq_id] for seq_id in sorted(outputs.keys())]
        # 每个 token_ids 解码成文本，包装成 {"text": ..., "token_ids": ...}
        outputs = [{"text": self.tokenizer.decode(token_ids), "token_ids": token_ids} for token_ids in outputs]
        # 返回结果列表，和输入 prompts 一一对应
        return outputs