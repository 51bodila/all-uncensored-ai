import os
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_features_common import FeatureTest, make_model

from uai import compare, ollama


class RequestedQuantTests(FeatureTest):
    def setUp(self):
        super().setUp()
        self.model = make_model("example", hf_repo="org/example-GGUF",
                                quants={"Q4_K_M": 4.0, "Q3_K_M": 3.0, "Q8_0": 8.0})
        self.q4 = "hf.co/org/example-GGUF:Q4_K_M"
        self.q3 = "hf.co/org/example-GGUF:Q3_K_M"
        self.hw = {"mode": "cpu", "budget_gb": 6.0, "free_disk_gb": 50.0}

    def test_different_installed_quant_does_not_satisfy_explicit_request(self):
        self.assertEqual(compare.resolve(self.q3, [self.model], [self.q4]), (None, self.model))

    def test_downloads_requested_quant_even_when_default_is_installed(self):
        with mock.patch.object(compare.ui, "ask_yes_no", return_value=True), \
                mock.patch.object(ollama, "pull", return_value=True) as pull:
            result = compare.ensure_local(self.q3, [self.model], self.hw, True, True, [self.q4])
        self.assertEqual(result, (self.q3, None))
        pull.assert_called_once_with(self.q3, 3.0, True)

    def test_oversized_requested_quant_is_not_silently_replaced(self):
        ref = "hf.co/org/example-GGUF:Q8_0"
        with mock.patch.object(ollama, "pull") as pull:
            name, error = compare.ensure_local(ref, [self.model], self.hw, True, True, [])
        self.assertIsNone(name)
        self.assertIn("Q8_0", error)
        pull.assert_not_called()

    def test_unknown_requested_quant_does_not_download_another(self):
        ref = "hf.co/org/example-GGUF:IQ2_XS"
        with mock.patch.object(ollama, "pull") as pull:
            name, error = compare.ensure_local(ref, [self.model], self.hw, True, True, [])
        self.assertIsNone(name)
        self.assertIn("IQ2_XS", error)
        pull.assert_not_called()

    def test_unqualified_model_keeps_existing_preference(self):
        self.assertEqual(compare.resolve("example", [self.model], [self.q3, self.q4]),
                         (self.q4, self.model))

    def test_existing_requested_quant_is_reused(self):
        self.assertEqual(compare.resolve(self.q3, [self.model], [self.q4, self.q3]), (self.q3, None))


if __name__ == "__main__":
    unittest.main()
