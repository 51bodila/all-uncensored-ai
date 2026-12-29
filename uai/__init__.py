"""all-uncensored-ai: the strongest uncensored local model your computer can run, through Ollama."""

import re
from pathlib import Path


def _version():
    """Read the one version: installed metadata, else [project] in pyproject.toml."""
    try:
        from importlib.metadata import PackageNotFoundError, version
        return version("uai")
    except (ImportError, PackageNotFoundError):
        pass
    text = Path(__file__).resolve().parent.parent.joinpath("pyproject.toml").read_text(encoding="utf-8")
    m = re.search(r'(?ms)^\[project\].*?^version\s*=\s*"([^"]+)"', text)
    return m.group(1) if m else "0.0.0"


__version__ = _version()

SITE_URL = "https://0xcodila.com/uncensored-ai/"
SITE_MODELS_URL = "https://0xcodila.com/uncensored-ai/models.json"
REPO_MODELS_URL = "https://raw.githubusercontent.com/51bodila/all-uncensored-ai/main/data/models.json"
FOLLOW = "Follow @0xCodila"
