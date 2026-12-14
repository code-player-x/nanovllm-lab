import unittest

if __package__:
    from .test_layer0 import isolated
else:
    from test_layer0 import isolated


class Layer3(unittest.TestCase):
    def test_31(self):
        with isolated():
            from nanovllm.engine.block_manager import BlockManager
            from nanovllm.engine.sequence import Sequence

            size = Sequence.block_size
            manager = BlockManager(3, size)
            prefix = list(range(size))
            a, b = (Sequence(prefix + [tail]) for tail in (501, 502))
            self.assertEqual(manager.can_allocate(a), 0)
            manager.allocate(a, 0)
            shared, tail = a.block_table
            print("allocated:", a.block_table, "free:", list(manager.free_block_ids))
            self.assertEqual(manager.used_block_ids, {shared, tail})
            self.assertTrue(manager.used_block_ids.isdisjoint(manager.free_block_ids))
            self.assertEqual(manager.can_allocate(b), -1)
            a.num_scheduled_tokens = len(a)
            manager.hash_blocks(a)
            hits = manager.can_allocate(b)
            self.assertEqual(hits, 1)
            manager.allocate(b, hits)
            block = manager.blocks[shared]
            print("hits:", hits, "tables:", a.block_table, b.block_table, "refs:", block.ref_count)
            self.assertEqual(b.num_cached_tokens, size)
            self.assertEqual(b.block_table[0], shared)
            self.assertNotEqual(b.block_table[1], tail)
            self.assertEqual(block.ref_count, 2)
            manager.deallocate(a)
            self.assertEqual(block.ref_count, 1)
            self.assertNotIn(shared, manager.free_block_ids)
            self.assertIn(tail, manager.free_block_ids)
            manager.deallocate(b)
            print("released:", list(manager.free_block_ids), "refs:", block.ref_count)
            self.assertEqual(block.ref_count, 0)
            self.assertEqual(b.num_cached_tokens, 0)
            self.assertFalse(a.block_table or b.block_table or manager.used_block_ids)
            self.assertCountEqual(manager.free_block_ids, range(3))
            self.assertEqual(manager.can_allocate(b), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
