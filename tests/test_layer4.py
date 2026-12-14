import importlib
import sys
import unittest
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

if __package__:
    from .test_layer0 import isolated
else:
    from test_layer0 import isolated


class Layer4(unittest.TestCase):
    def test_41(self):
        with isolated(), TemporaryDirectory() as model:
            del sys.modules["nanovllm.engine.llm_engine"]
            tokenizer = SimpleNamespace(eos_token_id=42)
            sys.modules["transformers"].AutoTokenizer = Mock()
            load_tokenizer = sys.modules["transformers"].AutoTokenizer.from_pretrained
            load_tokenizer.return_value = tokenizer

            ctx = Mock()
            events = [object(), object()]
            workers = [Mock(), Mock()]
            ctx.Event.side_effect = events
            ctx.Process.side_effect = workers
            torch = ModuleType("torch")
            torch.__path__ = []
            torch.multiprocessing = ModuleType("torch.multiprocessing")
            torch.multiprocessing.get_context = Mock(return_value=ctx)
            sys.modules["torch"] = torch
            sys.modules["torch.multiprocessing"] = torch.multiprocessing

            for name, attrs in (
                ("tqdm", {"__path__": []}),
                ("tqdm.auto", {"tqdm": Mock()}),
                ("nanovllm.engine.model_runner", {"ModelRunner": Mock()}),
                ("nanovllm.engine.scheduler", {"Scheduler": Mock()}),
            ):
                module = ModuleType(name)
                vars(module).update(attrs)
                sys.modules[name] = module

            engine_mod = importlib.import_module("nanovllm.engine.llm_engine")
            with patch.object(engine_mod.atexit, "register") as register:
                engine = engine_mod.LLMEngine(model, kvcache_block_size=512,
                                             tensor_parallel_size=3, extra_option=True)
            cfg, rank, main_events = engine_mod.ModelRunner.call_args.args
            self.assertEqual((cfg.model, cfg.kvcache_block_size, cfg.eos), (model, 512, 42))
            self.assertFalse(hasattr(cfg, "extra_option"))
            self.assertEqual(engine_mod.Sequence.block_size, 512)
            torch.multiprocessing.get_context.assert_called_once_with("spawn")
            self.assertEqual(rank, 0)
            self.assertEqual(main_events, events)
            self.assertIs(main_events, engine.events)
            self.assertEqual(engine.ps, workers)
            self.assertEqual(ctx.Process.call_count, 2)
            for rank, (worker, event, request) in enumerate(zip(workers, events, ctx.Process.call_args_list), 1):
                self.assertIs(request.kwargs["target"], engine_mod.ModelRunner)
                self.assertEqual(request.kwargs["args"], (cfg, rank, event))
                worker.start.assert_called_once_with()
            load_tokenizer.assert_called_once_with(model, use_fast=True)
            self.assertIs(engine.tokenizer, tokenizer)
            engine_mod.Scheduler.assert_called_once_with(cfg)
            register.assert_called_once_with(engine.exit)
            print("worker ranks: [1, 2], main rank: 0, block size:", cfg.kvcache_block_size, "EOS:", cfg.eos)
            runner = engine.model_runner
            engine.exit()
            runner.call.assert_called_once_with("exit")
            for worker in workers:
                worker.join.assert_called_once_with()


if __name__ == "__main__":
    unittest.main(verbosity=2)
