"""Keep GitHub Actions pinned to immutable commits and updated by Dependabot."""
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WORKFLOWS = ROOT / ".github" / "workflows"
USE_RE = re.compile(r"uses:\s*(\S+)")


class WorkflowPinTest(unittest.TestCase):
    def test_actions_are_pinned_to_sha(self):
        for path in sorted(WORKFLOWS.glob("*.yml")):
            for line in path.read_text(encoding="utf-8").splitlines():
                m = USE_RE.search(line)
                if not m:
                    continue
                ref = m.group(1)
                if ref.startswith("./") or ref.startswith("docker://"):
                    continue
                with self.subTest(workflow=path.name, ref=ref):
                    self.assertRegex(ref, r"^[^@]+@[0-9a-f]{40}$")

    def test_dependabot_updates_actions(self):
        text = (ROOT / ".github" / "dependabot.yml").read_text(encoding="utf-8")
        self.assertIn("github-actions", text)


if __name__ == "__main__":
    unittest.main()
