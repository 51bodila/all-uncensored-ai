import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "models.json"


class RealDataSmokeTests(unittest.TestCase):
    """The CLI against data/models.json, not the sample list."""

    def run_uai(self, *args):
        env = dict(os.environ, UAI_MODELS=str(DATA))
        return subprocess.run([sys.executable, str(ROOT / "uai.py")] + list(args), cwd=str(ROOT), env=env,
                              capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120)

    def test_list_reads_the_real_list(self):
        p = self.run_uai("list", "--profile", "rtx3060", "--json")
        self.assertEqual(p.returncode, 0, p.stderr)
        data = json.loads(p.stdout)
        self.assertFalse(data["sample_data"])
        self.assertEqual(Path(data["source"]).resolve(), DATA.resolve())
        self.assertGreater(data["total"], 100)
        self.assertEqual(len(data["models"]), data["count"])
        for m in data["models"]:
            self.assertTrue(m["id"] and m["device"] and m["hf_repo"] and m["quants"])
            self.assertIn(m["kind"], ("uncensored", "original"))
            self.assertIn(m["label"], ("fits", "slow", "no"))
            self.assertTrue(all(isinstance(v, (int, float)) and v > 0 for v in m["quants"].values()))

    def test_pick_returns_a_real_model_and_backups(self):
        p = self.run_uai("pick", "--profile", "rtx3060", "--json")
        self.assertEqual(p.returncode, 0, p.stderr)
        data = json.loads(p.stdout)
        self.assertFalse(data["sample_data"])
        self.assertIsNotNone(data["pick"])
        self.assertTrue(data["pick"]["id"])
        self.assertTrue(data["pick"]["ref"].startswith("hf.co/"))
        self.assertLessEqual(len(data["backups"]), 2)


if __name__ == "__main__":
    unittest.main()
