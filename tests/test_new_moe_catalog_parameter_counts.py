import unittest
from test_features_update_models import um

class MoeParameterTests(unittest.TestCase):
    def test_invalid_optional_header_counts_leave_the_expert_fallback(self):
        for count in (True,'unknown',-1,float('nan'),float('inf')):
            with self.subTest(count=count):
                self.assertEqual(um.params_from_name('Mixtral-8x7B',count),(56,None))

    def test_expert_notation_is_not_read_as_one_expert(self):
        self.assertEqual(um.params_from_name('Mixtral-8x7B-Instruct'),(56,None))
        self.assertEqual(um.params_from_name('Experts-4x3.5B-A2B'),(14,2))
    def test_measured_gguf_total_wins_for_shared_expert_architectures(self):
        self.assertEqual(um.params_from_name('Mixtral-8x7B',46700000000),(46.7,None))
    def test_dense_and_existing_active_notation_are_preserved(self):
        self.assertEqual(um.params_from_name('Foo-35B-A3B'),(35,3))
    def test_large_expert_models_do_not_enter_the_phone_catalog(self):
        entries=um.build_entries('fixture/Experts-8x7B-GGUF',{'tags':[]},None,{'Q4_K_M':(4_000_000_000,1)},False)
        self.assertEqual([e['platform'] for e in entries],['computer'])
