import sys
import unittest
from tempfile import TemporaryDirectory
from types import ModuleType
from unittest.mock import Mock, patch

if __package__:
    from .test_layer0 import isolated
else:
    from test_layer0 import isolated


class Generate(unittest.TestCase):
    def test_42(self):
        with isolated(), TemporaryDirectory() as model:
            for name in list(sys.modules):
                if name == "nanovllm" or name.startswith("nanovllm."):
                    del sys.modules[name]
            for name in ("torch", "torch.multiprocessing", "tqdm", "tqdm.auto",
                         "nanovllm.engine.model_runner"):
                sys.modules[name] = ModuleType(name)
            sys.modules["torch"].multiprocessing = sys.modules["torch.multiprocessing"]
            sys.modules["torch"].multiprocessing.get_context = Mock()
            sys.modules["tqdm.auto"].tqdm = Mock()
            sys.modules["nanovllm.engine.model_runner"].ModelRunner = Mock()
            tokenizer = Mock(eos_token_id=99)
            tokenizer.encode.return_value = [1, 2]
            tokenizer.decode.side_effect = lambda ids: "/".join(map(str, ids))
            sys.modules["transformers"].AutoTokenizer = Mock()
            sys.modules["transformers"].AutoTokenizer.from_pretrained.return_value = tokenizer

            from nanovllm import LLM, SamplingParams
            from nanovllm.engine.llm_engine import LLMEngine
            self.assertIs(LLM.generate, LLMEngine.generate)
            with patch("atexit.register"):
                engine = LLM(model, num_kvcache_blocks=4)
            with patch.object(engine, "step", side_effect=[([], 2), ([(0, [8])], -1)]) as step, patch.object(engine.scheduler, "is_finished", side_effect=[False, False, True]):
                result = engine.generate(["hello"], SamplingParams(max_tokens=1), use_tqdm=False)
                self.assertEqual(step.call_count, 2)
                self.assertEqual(result, [{"text": "8", "token_ids": [8]}])
                queued = engine.scheduler.waiting.popleft()
                self.assertEqual(queued.token_ids, [1, 2])
                tokenizer.encode.assert_called_once_with("hello")
                print("mock step:", result)

            engine.model_runner.call.side_effect = [[7, 99], [9]]
            calls = []
            real_step = engine.step

            def observe_step():
                calls.append(real_step())
                return calls[-1]

            params = [SamplingParams(max_tokens=2), SamplingParams(max_tokens=3)]
            with patch.object(engine, "step", side_effect=observe_step):
                outputs = engine.generate([[1, 2], [3]], params, use_tqdm=False)
            print("real steps:", calls)
            print("outputs:", outputs)
            self.assertEqual(calls, [([(2, [99])], 3), ([(1, [7, 9])], -1)])
            self.assertEqual(outputs, [{"text": "7/9", "token_ids": [7, 9]},
                                       {"text": "99", "token_ids": [99]}])
            tokenizer.encode.assert_called_once_with("hello")
            self.assertTrue(engine.is_finished())
            self.assertFalse(engine.scheduler.block_manager.used_block_ids)


if __name__ == "__main__":
    unittest.main(verbosity=2)
