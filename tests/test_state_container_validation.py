import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock
from uai import remove, state


class StateContainerTests(unittest.TestCase):
    def test_invalid_known_container_types_use_safe_defaults(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(state, "HOME", Path(folder)):
            state.path().write_text(json.dumps({"pulled": "org/model", "my_ai": [],
                                                "model": 42, "ollama_installed_by_us": "false",
                                                "extension": {"kept": True}}))
            loaded = state.load()
            self.assertEqual(loaded["pulled"], [])
            self.assertIsNone(loaded["my_ai"])
            self.assertIsNone(loaded["model"])
            self.assertFalse(loaded["ollama_installed_by_us"])
            self.assertEqual(loaded["extension"], {"kept": True})
            self.assertEqual(remove.plan(loaded, ["org/model:latest"]), [])

    def test_invalid_pulled_entries_are_ignored_without_losing_valid_refs(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(state, "HOME", Path(folder)):
            state.path().write_text(json.dumps({"pulled": ["valid", None, {}, 3, ""], "model": "legacy-id"}))
            loaded = state.load()
            self.assertEqual(loaded["pulled"], ["valid"])
            self.assertEqual(loaded["model"], "legacy-id")


if __name__ == "__main__":
    unittest.main()
