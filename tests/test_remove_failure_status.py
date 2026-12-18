import io
import json
import types
import unittest
from contextlib import redirect_stdout
from unittest import mock

from uai import ollama, remove


class RemovalStatusTests(unittest.TestCase):
    def invoke(self, accepted, removed):
        output = io.StringIO()
        args = types.SimpleNamespace(json=True, yes=True)
        with mock.patch.object(ollama, "_load_state", return_value={"pulled": ["model"]}), \
                mock.patch.object(ollama, "installed", return_value=True), \
                mock.patch.object(ollama, "start_server", return_value=True), \
                mock.patch.object(ollama, "list_local", return_value=["model:latest"]), \
                mock.patch.object(remove.ui, "ask_yes_no", return_value=accepted), \
                mock.patch.object(ollama, "remove_model", return_value=removed), \
                mock.patch.object(remove, "_forget") as forget, redirect_stdout(output):
            code = remove.cmd(args, {}, [])
        return code, json.loads(output.getvalue()), forget

    def test_failed_removal_is_not_reported_as_success(self):
        code, data, forget = self.invoke(True, False)
        self.assertEqual(code, 1)
        self.assertFalse(data["ok"])
        self.assertEqual(data["failed"], ["downloaded model model:latest"])
        self.assertEqual(data["removed"], [])
        forget.assert_not_called()

    def test_declining_removal_is_not_a_failure(self):
        code, data, forget = self.invoke(False, False)
        self.assertEqual(code, 0)
        self.assertTrue(data["ok"])
        self.assertEqual(data.get("failed", []), [])
        forget.assert_not_called()


if __name__ == "__main__":
    unittest.main()
