import re
import unittest
from pathlib import Path

from uai import __version__

ROOT = Path(__file__).resolve().parent.parent


class VersionTests(unittest.TestCase):
    def test_version_looks_like_a_release(self):
        self.assertRegex(__version__, r"^\d+\.\d+\.\d+$")

    def test_pyproject_is_the_only_version_literal(self):
        text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
        m = re.search(r'(?ms)^\[project\].*?^version\s*=\s*"([^"]+)"', text)
        self.assertIsNotNone(m)
        self.assertEqual(m.group(1), __version__)

    def test_init_has_no_hard_coded_version(self):
        text = (ROOT / "uai" / "__init__.py").read_text(encoding="utf-8")
        self.assertIsNone(re.search(r'__version__\s*=\s*"\d', text))


if __name__ == "__main__":
    unittest.main()
