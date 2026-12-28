import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from uai import kv, state
from uai.models import Model


class CacheValidationTests(unittest.TestCase):
    def tearDown(self):
        kv.reset_cache({})

    def test_non_object_cache_falls_back_to_estimate(self):
        model = Model(id="m", name="M", hf_repo="org/model", params_b=8)
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(state, "HOME", Path(folder)):
            for data in ([], None, 4, "old format"):
                with self.subTest(data=data):
                    (Path(folder) / "kv.json").write_text(json.dumps(data))
                    kv.reset_cache()
                    self.assertFalse(kv.is_known(model, "Q4_K_M"))
                    self.assertEqual(kv.cost(model, "Q4_K_M"), (kv.estimate(model), 0))

    def test_invalid_costs_are_not_treated_as_known(self):
        model = Model(id="m", name="M", hf_repo="org/model", params_b=8)
        for value in (True, -1, float("nan"), float("inf"), ["bad", 0], [-1, 0],
                      [1, -2], [0, 0], [1], [1, 2, 3], [1.5, 0], [True, 0], {}):
            with self.subTest(value=value):
                kv.reset_cache({"org/model:Q4_K_M": value})
                self.assertFalse(kv.is_known(model, "Q4_K_M"))
                self.assertEqual(kv.cost(model, "Q4_K_M"), (kv.estimate(model), 0))

    def test_valid_legacy_and_sliding_window_costs_remain_usable(self):
        model = Model(id="m", name="M", hf_repo="org/model")
        for value, expected in ((4096, (4096, 0)), ([4096, 8192], (4096, 8192)),
                                ([0, 8192], (0, 8192))):
            with self.subTest(value=value):
                kv.reset_cache({"org/model:": value})
                self.assertTrue(kv.is_known(model, "Q4_K_M"))
                self.assertEqual(kv.cost(model, "Q4_K_M"), expected)


if __name__ == "__main__":
    unittest.main()
