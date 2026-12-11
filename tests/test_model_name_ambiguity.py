import unittest
from uai.models import Model, find


class ModelNameAmbiguityTests(unittest.TestCase):
    def test_punctuation_normalization_does_not_choose_an_arbitrary_model(self):
        first = Model(id="first", name="Alpha-8B", hf_repo="one/alpha-8b")
        second = Model(id="second", name="Alpha_8B", hf_repo="two/alpha-8b")
        self.assertIsNone(find("Alpha 8B", [first, second]))
        self.assertIsNone(find("Alpha 8B", [second, first]))
        self.assertIs(find("first", [second, first]), first)
        self.assertIs(find("two/alpha-8b", [first, second]), second)

    def test_unique_normalized_match_is_preserved(self):
        model = Model(id="alpha-eight", name="Alpha-8B", hf_repo="one/alpha-8b")
        self.assertIs(find("Alpha 8B", [model]), model)


if __name__ == "__main__":
    unittest.main()
