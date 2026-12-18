import json
import unittest
from uai import models


class FiniteMetadataTests(unittest.TestCase):
    def test_invalid_scores_and_parameter_counts_do_not_poison_the_catalog(self):
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value):
                item = {"name": "Example", "hf_repo": "org/model", "ugi": value,
                        "natint": value, "w10": value, "params_b": value}
                model = models.normalize([item])[0]
                self.assertIsNone(model.ugi)
                self.assertIsNone(model.natint)
                self.assertIsNone(model.w10)
                self.assertIsNone(model.params_b)
                json.dumps(model.to_dict(), allow_nan=False)

    def test_invalid_download_sizes_are_not_candidates(self):
        for value in (float("nan"), float("inf"), -2, "-2 GB", "0 GB"):
            with self.subTest(value=value):
                model = models.normalize([{"name": "Example", "hf_repo": "org/model",
                                           "quants": {"Q4_K_M": value, "Q2_K": 2.5}}])[0]
                self.assertEqual(model.quants, {"Q2_K": 2.5})

    def test_zero_scores_and_valid_metadata_remain_usable(self):
        model = models.normalize([{"name": "Example", "params_b": 8, "ugi": 0, "natint": 41.5,
                                   "quants": {"Q4_K_M": "5.4 GB"}}])[0]
        self.assertEqual((model.params_b, model.ugi, model.natint), (8, 0, 41.5))
        self.assertEqual(model.quants, {"Q4_K_M": 5.4})


if __name__ == "__main__":
    unittest.main()
