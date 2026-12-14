import os
import sys
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

if __package__:
    from .test_layer0 import isolated
else:
    from test_layer0 import isolated


class Layer2(unittest.TestCase):
    def test_21(self):
        with isolated():
            if os.getenv("LAB_REAL_BLOCKS") != "1":
                module = ModuleType("nanovllm.engine.block_manager")
                module.BlockManager = Mock()
                manager = module.BlockManager.return_value
                manager.can_allocate.return_value = 0
                manager.can_append.return_value = True
                manager.allocate.side_effect = lambda seq, hits: seq.block_table.append(seq.seq_id)
                manager.deallocate.side_effect = lambda seq: seq.block_table.clear()
                sys.modules[module.__name__] = module

            from nanovllm.engine.scheduler import Scheduler
            from nanovllm.engine.sequence import Sequence, SequenceStatus
            from nanovllm import SamplingParams

            for limit, budget, expected in [(2, 12, 2), (3, 5, 1), (3, 6, 2)]:
                with self.subTest(limit=limit, budget=budget):
                    cfg = SimpleNamespace(max_num_seqs=limit, max_num_batched_tokens=budget,
                                          eos=99, kvcache_block_size=256, num_kvcache_blocks=16)
                    scheduler = Scheduler(cfg)
                    self.assertTrue(scheduler.is_finished())
                    requests = [Sequence([1, 2, i], SamplingParams(max_tokens=2)) for i in range(3)]
                    for seq in requests:
                        scheduler.add(seq)
                    self.assertFalse(scheduler.is_finished())
                    for step in range(6):
                        batch, prefill = scheduler.schedule()
                        counts = [s.num_scheduled_tokens for s in batch]
                        print(limit, budget, [s.seq_id for s in batch], "prefill:", prefill, counts)
                        self.assertTrue(0 < len(batch) <= limit)
                        self.assertLessEqual(sum(counts), budget)
                        self.assertEqual(counts, [3 if prefill else 1] * len(batch))
                        if step == 0:
                            self.assertTrue(prefill)
                            self.assertEqual(batch, requests[:expected])
                            self.assertEqual(list(scheduler.waiting), requests[expected:])
                            self.assertEqual(list(scheduler.running), batch)
                        scheduler.postprocess(batch, [7 if prefill else 8] * len(batch), prefill)
                        if scheduler.is_finished():
                            break
                    self.assertTrue(scheduler.is_finished())
                    for seq in requests:
                        self.assertEqual(seq.status, SequenceStatus.FINISHED)
                        self.assertEqual(seq.completion_token_ids, [7, 8])
                        self.assertEqual(seq.block_table, [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
