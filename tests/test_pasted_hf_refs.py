import unittest
from uai.models import parse_ref


class PastedReferenceTests(unittest.TestCase):
    def test_quoted_model_argument_in_an_ollama_command(self):
        for text in ('ollama run "hf.co/org/model:Q4_K_M"',
                     "ollama pull 'hf.co/org/model:Q4_K_M'"):
            with self.subTest(text=text):
                self.assertEqual(parse_ref(text), ("org/model", "Q4_K_M"))

    def test_url_metadata_is_not_part_of_repo_or_quant(self):
        for text in ("https://huggingface.co/org/model/blob/main/model.Q4_K_M.gguf?download=true#file",
                     "https://hf.co/org/model:Q4_K_M?download=true",
                     "https://hf.co/org/model:Q4_K_M#details"):
            with self.subTest(text=text):
                self.assertEqual(parse_ref(text), ("org/model", "Q4_K_M"))
        self.assertEqual(parse_ref("https://huggingface.co/org/model#readme"), ("org/model", None))


if __name__ == "__main__":
    unittest.main()
