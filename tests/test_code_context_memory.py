import unittest
from uai import code, kv
from uai.models import Model


class CodingContextMemoryTests(unittest.TestCase):
    def tearDown(self):
        kv.reset_cache({})

    def test_known_dense_model_cannot_use_the_generic_64k_estimate(self):
        model = Model(id="dense", name="Dense", hf_repo="org/dense", quants={"Q4_K_M": 5})
        state = {"model": {"id": "dense", "size_gb": 5},
                 "my_ai": {"ref": "hf.co/org/dense:Q4_K_M", "num_ctx": 8192}}
        kv.reset_cache({"org/dense:Q4_K_M": [262144, 0]})
        result = code.context_check({"budget_gb": 14}, state, [model])
        self.assertEqual(result["max_ctx"], 16384)
        self.assertFalse(result["holds_64k"])

    def test_unknown_architecture_keeps_existing_fallback(self):
        kv.reset_cache({})
        state = {"model": {"size_gb": 5}, "my_ai": {"ref": "local-model", "num_ctx": 8192}}
        result = code.context_check({"budget_gb": 14}, state, [])
        self.assertEqual(result["max_ctx"], 65536)


if __name__ == "__main__":
    unittest.main()
