import sys
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

if __package__:
    from .test_layer0 import isolated
else:
    from test_layer0 import isolated


class Runner(unittest.TestCase):
    def test_51(self):
        with isolated():
            torch = MagicMock()
            sys.modules["torch"] = torch
            sys.modules["torch.distributed"] = torch.distributed
            torch.inference_mode.return_value = lambda fn: fn
            for name in ("models.qwen3", "layers.sampler", "utils.context", "utils.loader"):
                sys.modules["nanovllm." + name] = MagicMock()
            from nanovllm.engine.model_runner import ModelRunner
            layers = [SimpleNamespace(k_cache=None, v_cache=None) for _ in range(2)]
            model = sys.modules["nanovllm.models.qwen3"].Qwen3ForCausalLM.return_value
            model.modules.return_value = layers
            mib = 1024 ** 2
            torch.cuda.mem_get_info.return_value = (6 * mib, 8 * mib)
            torch.cuda.memory_stats.return_value = {
                "allocated_bytes.all.peak": 2 * mib, "allocated_bytes.all.current": mib}
            torch.empty.return_value.__getitem__.side_effect = lambda index: index
            hf = SimpleNamespace(num_hidden_layers=2, num_key_value_heads=2,
                                 hidden_size=512, num_attention_heads=8,
                                 dtype=SimpleNamespace(itemsize=2))
            cfg = SimpleNamespace(model="mock", hf_config=hf, kvcache_block_size=256,
                                  enforce_eager=False, tensor_parallel_size=1,
                                  gpu_memory_utilization=0.75)
            with patch.object(ModelRunner, "warmup_model") as warmup, patch.object(
                    ModelRunner, "capture_cudagraph") as capture:
                runner = ModelRunner(cfg, 0, [])
                warmup.assert_called_once_with()
                capture.assert_called_once_with()
            print("blocks:", cfg.num_kvcache_blocks, "requested shape:", torch.empty.call_args.args)
            self.assertEqual(cfg.num_kvcache_blocks, 12)
            torch.empty.assert_called_once_with(2, 2, 12, 256, 2, 64)
            self.assertIs(runner.kv_cache, torch.empty.return_value)
            for i, layer in enumerate(layers):
                self.assertEqual((layer.k_cache, layer.v_cache), ((0, i), (1, i)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
