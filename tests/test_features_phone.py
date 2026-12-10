import os
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_features_common import Args, FeatureTest, make_model  # noqa: E402

from uai import phone  # noqa: E402

SMALL = make_model("tiny-1b", name="Tiny 1B", device="phone", hf_repo="test-org/tiny-1b-GGUF",
                   quants={"Q4_K_M": 0.8, "Q8_0": 1.4}, ugi=20, natint=20, params_b=1)
MID = make_model("mid-4b", name="Mid 4B", device="phone", hf_repo="test-org/mid-4b-GGUF",
                 quants={"Q4_K_M": 2.6, "Q6_K": 3.8, "Q3_K_M": 2.1}, ugi=40, natint=35, params_b=4)
NOREPO = make_model("ghost-3b", name="Ghost 3B", device="phone", hf_repo="",
                    quants={"Q4_K_M": 1.9}, ugi=90, natint=90)
COMPUTER = make_model("big-27b", name="Big 27B", device="computer", hf_repo="test-org/big-27b-GGUF",
                      quants={"Q4_K_M": 1.0}, ugi=99, natint=99)
ALL = [SMALL, MID, NOREPO, COMPUTER]


class RuleTests(unittest.TestCase):
    def test_budget(self):
        self.assertEqual(phone.model_budget(8, "ios"), 3.6)
        self.assertEqual(phone.model_budget(8, "android"), 4.0)
        self.assertEqual(phone.model_budget(8, None), 3.6)  # unknown: stricter rule

    def test_biggest_quant(self):
        self.assertEqual(phone.biggest_quant(MID, 4.0), ("Q6_K", 3.8))
        self.assertEqual(phone.biggest_quant(MID, 3.6), ("Q4_K_M", 2.6))
        self.assertEqual(phone.biggest_quant(MID, 2.0), (None, None))

    def test_iphone_vs_android_boundary(self):
        ios = phone.choose(ALL, phone.model_budget(8, "ios"))
        android = phone.choose(ALL, phone.model_budget(8, "android"))
        self.assertEqual((ios[0]["model"].id, ios[0]["quant"]), ("mid-4b", "Q4_K_M"))
        self.assertEqual((android[0]["model"].id, android[0]["quant"]), ("mid-4b", "Q6_K"))

    def test_only_phone_models_with_repo(self):
        ids = [e["model"].id for e in phone.choose(ALL, 10)]
        self.assertNotIn("big-27b", ids)
        self.assertNotIn("ghost-3b", ids)  # never guess a repo

    def test_small_phone(self):
        r = phone.choose(ALL, phone.model_budget(3, "ios"))
        self.assertEqual([(e["model"].id, e["quant"]) for e in r], [("tiny-1b", "Q4_K_M")])


class ParseTests(unittest.TestCase):
    def test_known_phones(self):
        self.assertEqual(phone.parse_query("iPhone 15 Pro")["ram_gb"], 8)
        self.assertEqual(phone.parse_query("iPhone 15 Pro")["platform"], "ios")
        self.assertEqual(phone.parse_query("iphone 15")["ram_gb"], 6)
        self.assertEqual(phone.parse_query("Apple iPhone 16 Pro Max")["ram_gb"], 8)
        s = phone.parse_query("Samsung Galaxy S24 Ultra")
        self.assertEqual((s["ram_gb"], s["platform"]), (12, "android"))
        self.assertEqual(phone.parse_query("Galaxy S24+")["ram_gb"], 12)
        self.assertEqual(phone.parse_query("Pixel 9 Pro XL")["ram_gb"], 16)
        self.assertEqual(phone.parse_query("iPhone SE (3rd generation)")["ram_gb"], 4)

    def test_storage_is_not_ram(self):
        self.assertEqual(phone.parse_query("iPhone 15 Pro 256GB")["ram_gb"], 8)

    def test_explicit_ram_wins(self):
        self.assertEqual(phone.parse_query("Pixel 8 12GB RAM")["ram_gb"], 12)

    def test_ram_numbers(self):
        q = phone.parse_query("8")
        self.assertEqual((q["ram_gb"], q["platform"], q["known"]), (8, None, False))
        self.assertEqual(phone.parse_query("6 GB")["ram_gb"], 6)
        q = phone.parse_query("8gb android")
        self.assertEqual((q["ram_gb"], q["platform"]), (8, "android"))
        self.assertEqual(phone.parse_query("iphone 6gb")["platform"], "ios")

    def test_unknown_model_number_is_not_ram(self):
        self.assertIsNone(phone.parse_query("iPhone 19")["ram_gb"])
        self.assertIsNone(phone.parse_query("android 8")["ram_gb"])
        self.assertIsNone(phone.parse_query("Fairphone 5")["ram_gb"])


class FileTests(unittest.TestCase):
    def test_gguf_file_for(self):
        files = ["README.md", "mid-4b.Q4_K_M.gguf", "mid-4b.Q6_K.gguf", "mmproj-mid-4b-Q4_K_M.gguf",
                 "mid-4b-Q4_K_M-00001-of-00002.gguf"]
        self.assertEqual(phone.gguf_file_for("Q4_K_M", files), "mid-4b.Q4_K_M.gguf")
        self.assertEqual(phone.gguf_file_for("Q6_K", files), "mid-4b.Q6_K.gguf")
        self.assertIsNone(phone.gguf_file_for("Q8_0", files))
        self.assertIsNone(phone.gguf_file_for("Q4_K_M", []))

    def test_known_file_from_list_first(self):
        m = make_model("x", device="phone", hf_repo="o/r", quants={"Q4_K_M": 1}, files={"Q4_K_M": "x.Q4_K_M.gguf"})
        with mock.patch.object(phone, "hf_files") as hf:
            self.assertEqual(phone.known_file(m, "Q4_K_M"), "x.Q4_K_M.gguf")
        hf.assert_not_called()

    def test_offline_file_unknown(self):
        with mock.patch.object(phone, "hf_files", return_value=None):
            self.assertIsNone(phone.known_file(MID, "Q4_K_M"))


class CmdTests(FeatureTest):
    def test_json(self):
        with mock.patch.object(phone, "hf_files", return_value=["mid-4b.Q4_K_M.gguf", "mid-4b.Q6_K.gguf"]):
            code, data, _ = self.run_json(phone.cmd, Args(json=True, phone=["iPhone", "15", "Pro"]), {}, ALL)
        self.assertEqual(code, 0)
        self.assertEqual(data["ram_gb"], 8)
        self.assertEqual(data["limit_gb"], 3.6)
        self.assertEqual(data["pick"]["hf_repo"], "test-org/mid-4b-GGUF")
        self.assertEqual(data["pick"]["file"], "mid-4b.Q4_K_M.gguf")
        self.assertEqual(len(data["steps"]), 4)
        self.assertIn("PocketPal AI", data["steps"][0])
        self.assertEqual(data["site"], "https://0xcodila.com/uncensored-ai/")

    def test_text_output(self):
        with mock.patch.object(phone, "hf_files", return_value=None):
            code, out, _ = self.run_cmd(phone.cmd, Args(phone="8gb android"), {}, ALL)
        self.assertEqual(code, 0)
        self.assertIn("test-org/mid-4b-GGUF", out)
        self.assertIn("ending in Q6_K.gguf", out)
        self.assertIn("https://0xcodila.com/uncensored-ai/", out)
        self.assertNotIn("\u2014", out)

    def test_unknown_phone_json(self):
        code, data, _ = self.run_json(phone.cmd, Args(json=True, phone="Fairphone 5"), {}, ALL)
        self.assertEqual(code, 2)
        self.assertIn("RAM", data["error"])

    def test_nothing_fits(self):
        code, data, _ = self.run_json(phone.cmd, Args(json=True, phone="1"), {}, ALL)
        self.assertEqual(code, 1)
        self.assertIn("No phone model", data["error"])

    def test_interactive_asks_ram_and_type(self):
        answers = iter(["Fairphone 5", "6", "a"])
        with mock.patch.object(phone.ui, "ask", side_effect=lambda p: next(answers)), \
                mock.patch.object(phone, "hf_files", return_value=None):
            code, out, _ = self.run_cmd(phone.cmd, Args(), {}, ALL)
        self.assertEqual(code, 0)
        self.assertIn("Android", out)
        self.assertIn("3.0 GB", out)


if __name__ == "__main__":
    unittest.main()
