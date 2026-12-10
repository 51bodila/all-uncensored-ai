#!/usr/bin/env python3
"""Refresh data/models.json from the site list and check the Hugging Face repos in it.

Used by .github/workflows/update-models.yml (weekly). Python 3.9+ standard library only.

Steps:
  1. Download https://0xcodila.com/uncensored-ai/models.json
  2. Check that it is valid JSON and really looks like the model list
  3. Save it RAW, byte for byte, as data/models.json (never edited, never trimmed)
  4. Find every Hugging Face repo mentioned in it ("hf.co/<org>/<repo>" or
     "huggingface.co/<org>/<repo>" in any string, or keys like hf / repo / hf_repo)
     and check that https://huggingface.co/api/models/<org>/<repo> answers HTTP 200
  5. Write data/models-status.json: {"checked_at", "ok": [...], "missing": [...], ...}
     Missing repos stay in the raw file; the CLI skips them.

Files are only rewritten when something really changed, so the workflow can commit
"only if changed". Exit code 0 = fine (changed or not), 1 = error (nothing written).

Usage:
  python scripts/update_models.py [--url URL] [--data-dir DIR] [--commit-message FILE]
"""

import argparse
import concurrent.futures
import datetime
import json
import os
import random
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

SITE_URL = "https://0xcodila.com/uncensored-ai/models.json"
HF_API = "https://huggingface.co/api/models/"
USER_AGENT = "uncensored-ai-model-list-updater"
MAX_BYTES = 20 * 1024 * 1024

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = REPO_ROOT / "data"

# "hf.co/org/repo", "https://huggingface.co/org/repo/resolve/main/x.gguf", "hf.co/org/repo:Q4_K_M"
HF_URL_RE = re.compile(
    r"(?:https?://)?(?:www\.)?(?:hf\.co|huggingface\.co)/"
    r"([A-Za-z0-9][A-Za-z0-9._-]*)/([A-Za-z0-9][A-Za-z0-9._-]*)",
    re.IGNORECASE,
)
# A bare "org/repo" (optionally ":QUANT") in a repo-like key.
BARE_REPO_RE = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)/([A-Za-z0-9][A-Za-z0-9._-]*)(?::[A-Za-z0-9._-]+)?$")
# Keys (lowercase, only letters and digits) whose plain "org/repo" value is a Hugging Face repo.
REPO_KEYS = {
    "hf", "repo", "hfrepo", "huggingface", "huggingfacerepo", "hfid", "repoid",
    "hfmodel", "modelrepo", "ggufrepo", "hfname", "hfpath",
}
# First path parts on huggingface.co that are not an organization or user.
NOT_ORGS = {
    "api", "spaces", "datasets", "docs", "blog", "models", "settings", "join", "login",
    "papers", "collections", "organizations", "learn", "pricing", "tasks", "chat", "new",
    "search", "posts", "enterprise", "inference-endpoints", "static-proxy",
}


def log(msg):
    print(msg, flush=True)


def gh_annotation(kind, msg):
    """Show a warning/error in the GitHub Actions UI (plain print elsewhere)."""
    if os.environ.get("GITHUB_ACTIONS") == "true":
        print("::%s::%s" % (kind, msg.replace("\n", " ")), flush=True)
    else:
        print("%s: %s" % (kind, msg), flush=True)


# ---------------------------------------------------------------- download

def fetch(url, timeout=60, retries=3):
    """GET url, return bytes. Retries network errors and 429/5xx."""
    last = None
    for attempt in range(retries + 1):
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = resp.read(MAX_BYTES + 1)
            if len(data) > MAX_BYTES:
                raise ValueError("the file is larger than %d MB" % (MAX_BYTES // (1024 * 1024)))
            return data
        except urllib.error.HTTPError as e:
            last = e
            if e.code != 429 and e.code < 500:
                break
        except (urllib.error.URLError, OSError) as e:
            last = e
        if attempt < retries:
            time.sleep(2 * (2 ** attempt))
    raise RuntimeError("could not download %s: %s" % (url, last))


# ---------------------------------------------------------------- parsing

def _norm_key(key):
    return re.sub(r"[^a-z0-9]", "", str(key).lower())


def _clean_repo(org, name):
    name = name.rstrip(".")
    if name.lower().endswith(".git"):
        name = name[:-4]
    if not org or not name or org.lower() in NOT_ORGS:
        return None
    return "%s/%s" % (org, name)


def repos_in_string(text):
    out = set()
    for m in HF_URL_RE.finditer(text):
        repo = _clean_repo(m.group(1), m.group(2))
        if repo:
            out.add(repo)
    return out


def find_repos(node, key=None):
    """All Hugging Face repos mentioned anywhere in the raw JSON."""
    found = set()
    if isinstance(node, dict):
        for k, v in node.items():
            found |= find_repos(v, k)
    elif isinstance(node, list):
        for v in node:
            found |= find_repos(v, key)
    elif isinstance(node, str):
        found |= repos_in_string(node)
        if key is not None and _norm_key(key) in REPO_KEYS:
            m = BARE_REPO_RE.match(node.strip())
            if m:
                repo = _clean_repo(m.group(1), m.group(2))
                if repo:
                    found.add(repo)
    return found


def dedupe_case(repos):
    """Hugging Face repo names are case-insensitive: keep one spelling per repo."""
    seen = {}
    for r in sorted(repos):
        seen.setdefault(r.lower(), r)
    return sorted(seen.values(), key=str.lower)


def count_entries(raw):
    """Best-effort count of model entries (list, {"models": [...]}, or sections)."""
    def dict_list_len(v):
        return len([x for x in v if isinstance(x, dict)]) if isinstance(v, list) else 0

    if isinstance(raw, list):
        return dict_list_len(raw)
    if isinstance(raw, dict):
        total = 0
        for v in raw.values():
            if isinstance(v, list):
                total += dict_list_len(v)
            elif isinstance(v, dict):
                total += sum(dict_list_len(x) for x in v.values() if isinstance(x, list))
        return total
    return 0


def parse_list(data):
    """Parse and sanity-check downloaded bytes. Returns the JSON object. Raises ValueError."""
    try:
        raw = json.loads(data)
    except ValueError as e:
        snippet = data[:80].decode("utf-8", "replace").strip()
        raise ValueError("not valid JSON (%s). Starts with: %r" % (e, snippet))
    if not isinstance(raw, (list, dict)):
        raise ValueError("top level is %s, expected a list or an object" % type(raw).__name__)
    return raw


def try_normalize(raw):
    """Soft check with the CLI's own parser, if it can be imported. Returns a count or None."""
    sys.path.insert(0, str(REPO_ROOT))
    try:
        from uai.models import normalize
    except Exception as e:  # the CLI may not exist yet or may be broken; that is not our job here
        log("  (skipping the CLI parser check: %s)" % e)
        return None
    finally:
        sys.path.pop(0)
    try:
        return len(normalize(raw))
    except Exception as e:
        gh_annotation("warning", "uai.models.normalize() failed on the new list: %s" % e)
        return 0


# ---------------------------------------------------------------- Hugging Face check

def check_repo(repo, timeout=20, retries=3):
    """'ok' (HTTP 200), 'missing' (401/404/410: gone, private or never existed) or 'error'."""
    url = HF_API + repo
    for attempt in range(retries + 1):
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
        wait = 2 * (2 ** attempt)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                if resp.status == 200:
                    return "ok"
        except urllib.error.HTTPError as e:
            if e.code in (401, 404, 410):
                return "missing"
            if e.code == 429:
                try:
                    wait = max(wait, min(60, int(e.headers.get("Retry-After", "0"))))
                except ValueError:
                    pass
        except (urllib.error.URLError, OSError):
            pass
        if attempt < retries:
            time.sleep(wait + random.uniform(0, 1))
    return "error"


def check_all(repos, workers=4, timeout=20, retries=3):
    results = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(check_repo, r, timeout, retries): r for r in repos}
        for fut in concurrent.futures.as_completed(futures):
            results[futures[fut]] = fut.result()
    return results


# ---------------------------------------------------------------- output

def read_json_file(path):
    try:
        return json.loads(Path(path).read_bytes())
    except (OSError, ValueError):
        return None


def write_github_output(values):
    out = os.environ.get("GITHUB_OUTPUT")
    if not out:
        return
    with open(out, "a", encoding="utf-8") as f:
        for k, v in values.items():
            f.write("%s=%s\n" % (k, v))


def build_commit_message(entries, status):
    ok, missing, unchecked = status["ok"], status["missing"], status["unchecked"]
    counts = "%d entries, %d repos: %d ok, %d missing" % (entries, len(ok) + len(missing) + len(unchecked),
                                                         len(ok), len(missing))
    if unchecked:
        counts += ", %d not checked" % len(unchecked)
    lines = ["Update model list (%s)" % counts, ""]
    lines.append("Source: %s" % status["source"])
    if missing:
        lines += ["", "Missing on Hugging Face (kept in data/models.json, the CLI skips them):"]
        lines += ["- %s" % r for r in missing]
    if unchecked:
        lines += ["", "Could not be checked this time (not marked missing):"]
        lines += ["- %s" % r for r in unchecked]
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--url", default=os.environ.get("MODELS_URL", SITE_URL), help="model list URL")
    ap.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR), help="where models.json goes (default: data/)")
    ap.add_argument("--commit-message", default=None, help="write a commit message to this file")
    ap.add_argument("--workers", type=int, default=4, help="parallel Hugging Face checks (default 4)")
    ap.add_argument("--retries", type=int, default=3, help="retries per request (default 3)")
    ap.add_argument("--timeout", type=float, default=20.0, help="seconds per request (default 20)")
    ap.add_argument("--min-ratio", type=float, default=0.5,
                    help="refuse a list with fewer than this share of the current repos (default 0.5)")
    ap.add_argument("--force", action="store_true", help="skip the shrink check")
    args = ap.parse_args(argv)

    data_dir = Path(args.data_dir)
    list_path = data_dir / "models.json"
    status_path = data_dir / "models-status.json"

    # 1-2. download + validate
    log("Downloading %s" % args.url)
    try:
        data = fetch(args.url, timeout=max(args.timeout, 60), retries=args.retries)
        raw = parse_list(data)
    except (RuntimeError, ValueError) as e:
        gh_annotation("error", "Model list not updated: %s" % e)
        return 1
    entries = count_entries(raw)
    repos = dedupe_case(find_repos(raw))
    log("  %d bytes, %d entries, %d Hugging Face repos" % (len(data), entries, len(repos)))
    if not repos:
        gh_annotation("error", "No Hugging Face repos found in the list. The format may have changed; not updating.")
        return 1

    old_raw = read_json_file(list_path)
    if old_raw is not None and not args.force:
        old_repos = dedupe_case(find_repos(old_raw))
        if old_repos and len(repos) < args.min_ratio * len(old_repos):
            gh_annotation("error", "The new list has %d repos, the current one %d. That looks broken; not updating "
                                   "(run with --force to accept it)." % (len(repos), len(old_repos)))
            return 1

    normalized = try_normalize(raw)
    if normalized is not None:
        log("  uai.models.normalize() reads %d models from it" % normalized)
        if normalized == 0:
            gh_annotation("warning", "The CLI parser found 0 models in the new list. "
                                     "Update normalize() in uai/models.py for the new format.")

    # 4. Hugging Face check
    log("Checking %d repos on huggingface.co (%d at a time)" % (len(repos), args.workers))
    results = check_all(repos, workers=max(1, args.workers), timeout=args.timeout, retries=args.retries)
    ok = sorted([r for r, s in results.items() if s == "ok"], key=str.lower)
    missing = sorted([r for r, s in results.items() if s == "missing"], key=str.lower)
    unchecked = sorted([r for r, s in results.items() if s == "error"], key=str.lower)
    log("  ok: %d, missing: %d, not checked: %d" % (len(ok), len(missing), len(unchecked)))
    for r in missing:
        gh_annotation("warning", "Missing on Hugging Face: %s" % r)
    if len(unchecked) > max(5, len(repos) // 4):
        gh_annotation("error", "%d of %d repos could not be checked (Hugging Face down or rate limited?). "
                               "Nothing written; try again later." % (len(unchecked), len(repos)))
        return 1

    # 3 + 5. write files only when something changed
    data_dir.mkdir(parents=True, exist_ok=True)
    try:
        list_changed = list_path.read_bytes() != data
    except OSError:
        list_changed = True
    status = {
        "checked_at": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": args.url,
        "entries": entries,
        "ok": ok,
        "missing": missing,
        "unchecked": unchecked,
    }
    old_status = read_json_file(status_path)
    comparable = {k: v for k, v in status.items() if k != "checked_at"}
    old_comparable = {k: v for k, v in old_status.items() if k != "checked_at"} if isinstance(old_status, dict) else None
    status_changed = list_changed or comparable != old_comparable

    if list_changed:
        list_path.write_bytes(data)  # RAW: exactly the downloaded bytes
        log("Wrote %s" % list_path)
    if status_changed:
        status_path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
        log("Wrote %s" % status_path)
    changed = list_changed or status_changed
    if not changed:
        log("No changes.")

    if args.commit_message:
        Path(args.commit_message).write_text(build_commit_message(entries, status), encoding="utf-8")
    write_github_output({
        "changed": "true" if changed else "false",
        "entries": entries,
        "ok": len(ok),
        "missing": len(missing),
        "unchecked": len(unchecked),
    })
    return 0


if __name__ == "__main__":
    sys.exit(main())
