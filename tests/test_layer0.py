"""Run from the lab root with python tests/test_layer0.py Layer0.test_01."""
import sys
import unittest
from contextlib import contextmanager
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]


@contextmanager
def isolated():
    # Keep native modules loaded when patch.dict restores sys.modules.
    if find_spec("numpy") is not None:
        import_module("numpy")
    engine = ModuleType("nanovllm.engine.llm_engine")
    engine.LLMEngine = type("LLMEngine", (), {"generate": Mock()})
    hf = ModuleType("transformers")
    hf.AutoConfig = type("AutoConfig", (), {"from_pretrained": Mock()})
    hf.AutoConfig.from_pretrained.return_value = SimpleNamespace(max_position_embeddings=2048)
    with patch.object(sys, "path", [str(ROOT), *sys.path]), patch.dict(sys.modules):
        for name in list(sys.modules):
            if name == "nanovllm" or name.startswith("nanovllm."):
                del sys.modules[name]
        sys.modules[engine.__name__] = engine
        sys.modules[hf.__name__] = hf
        import nanovllm
        assert Path(nanovllm.__file__).resolve() == ROOT / "nanovllm" / "__init__.py"
        yield engine.LLMEngine, hf.AutoConfig


class Layer0(unittest.TestCase):
    def test_01(self):
        with isolated() as (base, _):
            from nanovllm.llm import LLM
            print("base:", LLM.__bases__, "inherited generate:", LLM.generate is base.generate)
            self.assertEqual(LLM.__bases__, (base,))
            self.assertIs(LLM.generate, base.generate)
            self.assertNotIn("generate", vars(LLM))
            self.assertNotIn("__init__", vars(LLM))

    def test_02(self):
        with isolated() as (_, loader), TemporaryDirectory() as path:
            from nanovllm.config import Config
            cfg = Config(model=path)
            print("config:", cfg)
            loader.from_pretrained.assert_called_once_with(path)
            self.assertIs(cfg.hf_config, loader.from_pretrained.return_value)
            self.assertEqual((cfg.max_num_batched_tokens, cfg.max_num_seqs), (16384, 512))
            self.assertEqual((cfg.kvcache_block_size, cfg.num_kvcache_blocks), (256, -1))
            self.assertEqual((cfg.tensor_parallel_size, cfg.gpu_memory_utilization), (1, 0.9))
            self.assertEqual((cfg.enforce_eager, cfg.eos), (False, -1))
            self.assertEqual(cfg.max_model_len, 2048)
            loader.from_pretrained.return_value.max_position_embeddings = 8192
            self.assertEqual(Config(model=path).max_model_len, 4096)
            self.assertEqual(Config(model=path, max_model_len=512).max_model_len, 512)
            for kwargs in (dict(kvcache_block_size=128), dict(tensor_parallel_size=0),
                           dict(tensor_parallel_size=9)):
                with self.subTest(kwargs=kwargs), self.assertRaises(AssertionError):
                    Config(model=path, **kwargs)
            with self.assertRaises(AssertionError):
                Config(model=str(Path(path) / "missing"))

    def test_03(self):
        with isolated():
            from nanovllm.sampling_params import SamplingParams
            default = SamplingParams()
            params = SamplingParams(temperature=0.6, max_tokens=256)
            print("default:", default, "custom:", params)
            self.assertEqual((default.temperature, default.max_tokens, default.ignore_eos),
                             (1.0, 64, False))
            self.assertEqual((params.temperature, params.max_tokens, params.ignore_eos),
                             (0.6, 256, False))
            with self.assertRaises(AssertionError):
                SamplingParams(temperature=0)
            from nanovllm import LLM, SamplingParams as PublicParams
            from nanovllm.llm import LLM as Wrapper
            self.assertIs(LLM, Wrapper)
            self.assertIs(PublicParams, SamplingParams)
            print("import ok")


if __name__ == "__main__":
    unittest.main(verbosity=2)
