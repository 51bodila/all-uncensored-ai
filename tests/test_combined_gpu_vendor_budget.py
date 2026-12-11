import unittest
from uai import detect, fit


class CombinedVendorBudgetTests(unittest.TestCase):
    def test_two_smaller_cards_are_counted_before_a_larger_other_vendor(self):
        cards = [{"vendor": "nvidia", "name": "GPU A", "vram_gb": 8.0},
                 {"vendor": "amd", "name": "GPU B", "vram_gb": 12.0},
                 {"vendor": "nvidia", "name": "GPU C", "vram_gb": 8.0}]
        for order in (cards, list(reversed(cards))):
            with self.subTest(order=[g["name"] for g in order]):
                hw = detect.finish({"os": "linux", "ram_gb": 32.0, "gpus": order})
                self.assertEqual(hw["vram_gb"], 16.0)
                self.assertEqual(hw["budget_gb"], 15.5)
                self.assertEqual(fit.label_for(14.0, hw), "fits")
                self.assertTrue(any("2 GPUs" in note for note in hw["notes"]))
                self.assertTrue(any("NVIDIA" in note for note in hw["notes"]))

    def test_cards_below_the_supported_memory_floor_are_not_aggregated(self):
        hw = detect.finish({"ram_gb": 16.0, "gpus": [
            {"vendor": "amd", "vram_gb": 4.0},
            {"vendor": "nvidia", "vram_gb": 2.0},
            {"vendor": "nvidia", "vram_gb": 2.0},
            {"vendor": "nvidia", "vram_gb": 2.0}]})
        self.assertEqual(hw["vram_gb"], 4.0)
        self.assertEqual(hw["budget_gb"], 4.0)


if __name__ == "__main__":
    unittest.main()
