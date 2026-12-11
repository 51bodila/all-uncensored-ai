import io
import json
import types
import unittest
from contextlib import redirect_stdout
from unittest import mock

from uai import cli, fit
from uai.models import Model


class OriginalOnlyPickTests(unittest.TestCase):
    def test_original_pick_counts_as_success_in_both_mode(self):
        model = Model(id="original", name="Original", hf_repo="org/model", kind="original")
        entry = {"model": model, "quant": "Q4_K_M", "size_gb": 2, "label": "fits", "composite": 1}
        empty = {"pick": None, "backups": [], "reasons": [], "skipped": []}
        original = dict(empty, pick=entry)
        both = {"uncensored": empty, "original": original, "difference": []}
        args = types.SimpleNamespace(json=True, kind="both", profile="laptop-8gb")
        output = io.StringIO()
        with mock.patch.object(fit, "pick_both", return_value=both), redirect_stdout(output):
            code = cli.cmd_pick(args, {"budget_gb": 4.8}, [model], "models.json")
        result = json.loads(output.getvalue())
        self.assertEqual(code, 0)
        self.assertTrue(result["ok"])
        self.assertIsNone(result["pick"])
        self.assertEqual(result["original"]["pick"]["id"], "original")

    def test_no_pick_still_reports_failure(self):
        empty = {"pick": None, "backups": [], "reasons": [], "skipped": []}
        both = {"uncensored": empty, "original": empty, "difference": []}
        args = types.SimpleNamespace(json=True, kind="both", profile="laptop-8gb")
        output = io.StringIO()
        with mock.patch.object(fit, "pick_both", return_value=both), redirect_stdout(output):
            code = cli.cmd_pick(args, {}, [], "models.json")
        self.assertEqual(code, 1)
        self.assertFalse(json.loads(output.getvalue())["ok"])


if __name__ == "__main__":
    unittest.main()
