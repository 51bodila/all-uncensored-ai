import unittest
from uai import kv

class KvMetadataTests(unittest.TestCase):
    def meta(self,heads):
        return {'general.architecture':'g','g.block_count':3,'g.attention.head_count':8,'g.attention.head_count_kv':heads,'g.embedding_length':1024}
    def test_incomplete_layer_arrays_are_unknown_not_underestimated(self):
        for heads in ([],[2],[2,2],[2,2,2,2]):
            with self.subTest(heads=heads): self.assertIsNone(kv.kv_cost(self.meta(heads)))
    def test_invalid_head_counts_are_unknown(self):
        for heads in ([2,-1,2],[2,1.5,2],[2,True,2],-1):
            with self.subTest(heads=heads): self.assertIsNone(kv.kv_cost(self.meta(heads)))
    def test_zero_heads_in_hybrid_layers_are_preserved(self):
        self.assertEqual(kv.kv_cost(self.meta([2,0,4])),(6*256*2,0))
