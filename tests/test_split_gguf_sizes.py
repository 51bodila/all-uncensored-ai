import unittest

from uai import fit


class SplitGgufSizeTests(unittest.TestCase):
    def test_incomplete_split_is_not_reported_as_a_smaller_model(self):
        siblings = [{"rfilename": "m-Q4_K_M-00001-of-00002.gguf", "size": 3_000_000_000}]
        self.assertEqual(fit.sizes_from_siblings(siblings), ({}, {}))

    def test_unknown_part_size_invalidates_the_whole_split(self):
        siblings = [
            {"rfilename": "m-Q4_K_M-00001-of-00002.gguf", "size": 3_000_000_000},
            {"rfilename": "m-Q4_K_M-00002-of-00002.gguf"},
        ]
        self.assertEqual(fit.sizes_from_siblings(siblings), ({}, {}))

    def test_complete_split_selects_first_part_regardless_of_api_order(self):
        siblings = [
            {"rfilename": "q8/m-Q8_0-00002-of-00002.gguf", "lfs": {"size": 2_000_000_000}},
            {"rfilename": "q8/m-Q8_0-00001-of-00002.gguf", "size": 3_000_000_000},
        ]
        self.assertEqual(fit.sizes_from_siblings(siblings),
                         ({"Q8_0": 5.0}, {"Q8_0": "q8/m-Q8_0-00001-of-00002.gguf"}))

    def test_distinct_models_with_same_quant_are_not_added_together(self):
        siblings = [
            {"rfilename": "base.Q4_K_M.gguf", "size": 4_000_000_000},
            {"rfilename": "instruct.Q4_K_M.gguf", "size": 4_500_000_000},
            {"rfilename": "instruct.Q8_0.gguf", "size": 8_000_000_000},
        ]
        self.assertEqual(fit.sizes_from_siblings(siblings),
                         ({"Q8_0": 8.0}, {"Q8_0": "instruct.Q8_0.gguf"}))

    def test_duplicate_entries_do_not_inflate_download_size(self):
        sibling = {"rfilename": "m.Q4_K_M.gguf", "size": 4_000_000_000}
        self.assertEqual(fit.sizes_from_siblings([sibling, sibling]),
                         ({"Q4_K_M": 4.0}, {"Q4_K_M": "m.Q4_K_M.gguf"}))

    def test_conflicting_split_totals_are_not_combined(self):
        siblings = [
            {"rfilename": "m-Q4_K_M-00001-of-00002.gguf", "size": 3_000_000_000},
            {"rfilename": "m-Q4_K_M-00002-of-00003.gguf", "size": 2_000_000_000},
            {"rfilename": "m-Q4_K_M-00003-of-00003.gguf", "size": 2_000_000_000},
        ]
        self.assertEqual(fit.sizes_from_siblings(siblings), ({}, {}))


if __name__ == "__main__":
    unittest.main()
