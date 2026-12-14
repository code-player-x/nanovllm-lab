# nanovllm-lab

## 项目定位（目标达成后的描述）

> 本项目以 nano-vLLM 为学习基线，从零手写实现了 PagedAttention 的 block 级 KV cache 管理、连续批处理调度和多进程张量并行执行，端到端跑通 Qwen3-0.6B。
> `nanovllm/` 为手抄基线，`extensions/` 为在原项目基础上自研的优化。

## 分层手抄与验收

每次只抄一个编号。完成后依次检查导入、运行 Demo、保留完整输出、对照原仓库差异。通过后勾选并进入下一项。卡住超过 20 分钟时记录现象和源码位置。所有模拟依赖仅在测试中生效。

### 第 0 层 · 数据与接口

- [x] 0.1 `llm.py`。核对直接父类与 generate 的来源，使用模拟引擎。
- [x] 0.2 `config.py`。用临时目录和模拟 AutoConfig 验证默认值、长度限制、块大小和并行度校验。
- [x] 0.3 `sampling_params.py`，最后补抄 `nanovllm/__init__.py` 的公开导入。验证默认值、0.6 和 256、非法温度及包入口。

在项目根目录用 PowerShell 运行单项。将 test_01 换为 test_02 或 test_03 可切换编号，去掉 Layer0.test_01 可跑整层。当前临时解释器仅用于 CPU 测试。

```powershell
& D:\Python311\python.exe -B tests/test_layer0.py Layer0.test_01
```

### 第 1 层 · 序列状态

- [x] 1.1 `engine/sequence.py`。以 [1, 2, 3] 和 max_tokens=10 创建序列，检查状态、块表、追加后的长度和 completion_token_ids，区分追加与调度状态切换。

### 第 2 层 · 调度

- [x] 2.1 `engine/scheduler.py`。模拟 BlockManager，加入 3 个序列，打印批次和 is_prefill，分别验证 token 与序列数上限、waiting/running、postprocess 和 is_finished。

### 第 3 层 · KV 块管理

- [x] 3.1 `engine/block_manager.py`。验证分配后块移出空闲队列、最后一次释放后归还、共享前缀命中和引用计数。换用真实管理器重跑 2.1。

### 第 4 层 · 引擎编排

- [x] 4.1 `engine/llm_engine.py` 的初始化与退出。模拟 ModelRunner、进程和 tokenizer，验证 Config 过滤、Sequence.block_size、spawn 分叉、rank 0 与 worker 的 Event 通知、eos、Scheduler、atexit。
- [x] 4.2 补齐 add_request、is_finished、step、generate。先模拟 step 验证编码、入队、循环与解码，再模拟 runner 验证真实 step 返回值。

### 第 5 层 · GPU 与模型

- [ ] 5.1 `engine/model_runner.py` 初始化、allocate_kv_cache、capture_cudagraph。先隔离模型和预热验证 KV 形状 [2, 层数, 块数, 块大小, KV 头数, 头维度]。原版初始化会执行预热，真实初始化留到模型依赖齐全后复测。
- [ ] 5.2 补齐 utils、layers、models/qwen3.py 和 runner 剩余方法。核对 prefill 的 flash_attn_varlen_func 和 decode 的 flash_attn_with_kvcache、块表读取。恢复真实依赖，运行 Hello 并打印文本。

### 第 6 层 · 端到端

- [ ] 6.1 `scripts/run_first_inference.py`。相同模型和采样设置下分别运行原版和手抄版，比较自我介绍、解释 KV Cache、123+456 的回答，记录显存、差异与报错。三题回答合理、无报错且显存合理后验收。

## 进度与卡点

- 2026-12-13 已建空骨架和第 0 层 Demo。0.1 模拟父类测试通过，仅有排版差异。真实导入缺少 LLMEngine，4.1 补测。模型由本人在 WSL 准备。
- 2026-12-13 0.2 通过。修正 Demo 中 AutoConfig 的类型模拟后，默认值、长度限制和非法参数测试通过。Windows 临时解释器缺 transformers，真实导入待补测。下一步 0.3。
- 2026-12-13 0.3 通过，第 0 层模拟依赖回归 3/3。真实包入口仍待 LLMEngine。下一步 1.1，使用 tests/test_layer1.py。
- 2026-12-13 1.1 通过，追加、跨块与两种序列化均已验证。真实导入仍待引擎。下一步 2.1，tests/test_layer2.py 默认模拟块管理，3.1 时设置 LAB_REAL_BLOCKS=1 复测。
- 2026-12-14 2.1 通过。模拟块管理验证三组预算、分块预填充、EOS 和抢占，语法树与原版一致。真实包导入待引擎。3.1 用 tests/test_layer3.py，再以真实块管理器重跑 2.1。
- 2026-12-14 3.1 通过。真实 NumPy 和 xxhash 下验证块分配、共享引用、回收及空闲前缀命中，真实 BlockManager 通过 2.1 三组预算回归。下一步 4.1，使用 tests/test_layer4.py。
- 2026-12-14 4.1、4.2 通过。模拟进程和推理依赖，真实引擎、调度与块管理完成乱序结束和按输入顺序输出。直接导入缺 tqdm。5.1 先用 tests/test_layer5.py 检查模拟分配参数，真实 GPU 和进程通信待测。
