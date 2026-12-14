import pickle
import unittest

if __package__:
    from .test_layer0 import isolated
else:
    from test_layer0 import isolated


class Layer1(unittest.TestCase):
    def test_11(self):
        with isolated():
            from nanovllm import SamplingParams
            from nanovllm.engine.sequence import Sequence, SequenceStatus

            prompt = [1, 2, 3]
            seq = Sequence(prompt, SamplingParams(max_tokens=10))
            print("before:", seq.token_ids, seq.status, seq.block_table, seq.max_tokens)
            self.assertEqual(seq.token_ids, [1, 2, 3])
            self.assertIsNot(seq.token_ids, prompt)
            self.assertEqual(seq.status, SequenceStatus.WAITING)
            self.assertEqual((seq.max_tokens, seq.num_cached_tokens, seq.num_scheduled_tokens), (10, 0, 0))
            self.assertEqual(seq.block_table, [])
            self.assertTrue(seq.is_prefill)
            self.assertEqual(seq.completion_token_ids, [])
            seq.append_token(4)
            print("after:", seq.token_ids, seq.status, seq.completion_token_ids)
            self.assertEqual(seq.status, SequenceStatus.WAITING)
            self.assertEqual(seq.prompt_token_ids, [1, 2, 3])
            self.assertEqual(seq.completion_token_ids, [4])
            self.assertEqual((len(seq), seq.last_token, seq[-1], seq.num_completion_tokens), (4, 4, 4, 1))
            self.assertFalse(seq.is_finished)
            seq.status = SequenceStatus.FINISHED
            self.assertTrue(seq.is_finished)

            full = Sequence(list(range(256)))
            self.assertNotEqual(full.seq_id, seq.seq_id)
            self.assertEqual((full.num_blocks, full.last_block_num_tokens), (1, 256))
            full.append_token(256)
            print("blocks:", full.num_blocks, "last block:", full.block(1))
            self.assertEqual((full.num_blocks, full.last_block_num_tokens), (2, 1))
            self.assertEqual(full.block(1), [256])
            for prefill in (True, False):
                full.is_prefill = prefill
                restored = pickle.loads(pickle.dumps(full))
                self.assertEqual((len(restored), restored.last_token), (257, 256))
                self.assertEqual(restored.token_ids, full.token_ids if prefill else [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
