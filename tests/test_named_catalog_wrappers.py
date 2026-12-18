import unittest
from uai import models


class NamedCatalogWrapperTests(unittest.TestCase):
    def test_named_wrapper_does_not_become_a_fake_model(self):
        entries = {"first": {"name": "First", "hf_repo": "org/first"},
                   "second": {"name": "Second", "hf_repo": "org/second"}}
        for key in ("models", "items", "data"):
            with self.subTest(key=key):
                found = models.normalize({"name": "Model catalog", key: entries})
                self.assertEqual([(m.id, m.name) for m in found], [("first", "First"), ("second", "Second")])

    def test_individual_model_with_nested_score_data_still_parses(self):
        found = models.normalize({"name": "Example", "hf_repo": "org/model", "data": {"ugi": 42}})
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0].ugi, 42)


if __name__ == "__main__":
    unittest.main()
