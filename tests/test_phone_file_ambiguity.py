import unittest
from uai import phone


class FileAmbiguityTests(unittest.TestCase):
    def test_multiple_models_with_same_quant_do_not_select_the_shortest_filename(self):
        names = ["a.Q4_K_M.gguf", "different-model.Q4_K_M.gguf"]
        self.assertIsNone(phone.gguf_file_for("Q4_K_M", names))
        self.assertIsNone(phone.gguf_file_for("Q4_K_M", list(reversed(names))))

    def test_duplicate_api_entries_are_one_file(self):
        self.assertEqual(phone.gguf_file_for("Q4_K_M", ["model.Q4_K_M.gguf"] * 2),
                         "model.Q4_K_M.gguf")

    def test_unique_model_file_still_ignores_projection_files(self):
        self.assertEqual(phone.gguf_file_for("Q4_K_M", ["mmproj.Q4_K_M.gguf", "model.Q4_K_M.gguf"]),
                         "model.Q4_K_M.gguf")


if __name__ == "__main__":
    unittest.main()
