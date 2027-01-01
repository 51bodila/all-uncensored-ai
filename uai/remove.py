"""uai remove: remove only what uai installed (from state.json), asking before each item.

Never touches other Ollama models or other files.
"""

import subprocess
from pathlib import Path

from uai import modelfile, ollama, state, ui


def add_arguments(p):
    pass


def _inside_home(path):
    try:
        Path(path).resolve().relative_to(Path(state.HOME).resolve())
        return True
    except (ValueError, OSError):
        return False


def _file_record(path):
    """Identity of the generated Modelfile, so a replaced file is never removed later."""
    if not isinstance(path, str) or not path:
        return None
    p = Path(path)
    try:
        if p != modelfile.modelfile_path() or p.is_symlink() or not p.is_file():
            return None
        if not _inside_home(p):
            return None
        info = p.stat()
    except (OSError, ValueError, RuntimeError):
        return None
    return {"path": path, "size": info.st_size, "mtime_ns": info.st_mtime_ns, "ino": info.st_ino}


def plan(st, local, ollama_present=True):
    """Items uai installed that are still present, in a safe removal order."""
    st = st or {}
    items = []
    my = st.get("my_ai") or {}
    if my:
        name = ollama.local_name(my.get("name") or modelfile.MY_AI, local)
        if name:
            items.append({"kind": "model", "name": name, "label": "my-ai (your assistant, %s)" % name})
    seen = set()
    for ref in st.get("pulled") or []:
        name = ollama.local_name(ref, local)
        if name and name.lower() not in seen:
            seen.add(name.lower())
            items.append({"kind": "model", "name": name, "label": "downloaded model %s" % name, "ref": ref})
    mf = my.get("modelfile")
    record = _file_record(mf) if mf else None
    if record:
        items.append({"kind": "file", "name": mf, "record": record, "label": "Modelfile %s" % mf})
    elif not my:
        pending = st.get("pending_modelfile")
        if isinstance(pending, dict):
            path = pending.get("path")
            if _file_record(path) == pending:
                items.append({"kind": "file", "name": path, "record": pending, "label": "Modelfile %s" % path})
    if st.get("ollama_installed_by_us") and ollama_present:
        items.append({"kind": "ollama", "name": "ollama", "method": st.get("ollama_install_method"),
                      "label": "Ollama itself (installed by uai)"})
    return items


def _forget(item):
    def f(st):
        if item["kind"] == "model":
            st["pulled"] = [r for r in (st.get("pulled") or []) if not ollama.same_model(r, item["name"])]
            my = st.get("my_ai") or {}
            if my and ollama.same_model(my.get("name") or modelfile.MY_AI, item["name"]):
                # The generated file lives on when the model goes; keep its identity for a later removal.
                record = _file_record(my.get("modelfile"))
                if record:
                    st["pending_modelfile"] = record
                st.pop("my_ai", None)
        elif item["kind"] == "file":
            my = st.get("my_ai")
            if isinstance(my, dict) and my.get("modelfile") == item["name"]:
                my.pop("modelfile", None)
            pending = st.get("pending_modelfile")
            if isinstance(pending, dict) and pending.get("path") == item["name"]:
                st.pop("pending_modelfile", None)
        elif item["kind"] == "ollama":
            st["ollama_installed_by_us"] = False
    ollama._update_state(f)


def _remove(item):
    if item["kind"] == "model":
        return ollama.remove_model(item["name"])
    if item["kind"] == "file":
        record = _file_record(item["name"])
        if record is None or ("record" in item and item["record"] != record):
            return False
        try:
            Path(item["name"]).unlink()
            return True
        except OSError:
            return False
    if item["kind"] == "ollama":
        argv, how = ollama.uninstall_plan(item.get("method"))
        if not argv:
            ui.info("Uninstall Ollama this way: %s" % how)
            return False
        try:
            return subprocess.call(argv) == 0
        except (OSError, subprocess.SubprocessError):
            ui.info("Uninstall Ollama this way: %s" % how)
            return False
    return False


def cmd(args, hw, models):
    js = ollama.is_json(args)
    yes = ollama.is_yes(args)
    st = ollama._load_state()
    present = ollama.installed()
    running = present and ollama.start_server()
    local = ollama.list_local() if running else []
    if present and not running and (st.get("my_ai") or st.get("pulled")):
        return ollama.fail(js, "Ollama is not running, so models cannot be removed. Start Ollama and try again.")
    items = plan(st, local, present)
    if not items:
        if js:
            ui.print_json({"ok": True, "removed": [], "kept": [], "message": "nothing installed by uai"})
        else:
            ui.info("Nothing to remove: uai has not installed anything that is still here.")
        return 0
    if js and not yes:
        ui.print_json({"ok": True, "dry_run": True, "would_remove": [i["label"] for i in items],
                       "hint": "run uai remove (asks before each) or add --yes"})
        return 0

    removed, kept = [], []
    for item in items:
        if item["kind"] == "ollama":
            # removing Ollama affects every model, so always ask, even with --yes
            if js:
                kept.append(item["label"])
                continue
            if running and any(not _ours(n, st) for n in ollama.list_local()):
                ui.warn("Ollama also has models that uai did not install. Removing Ollama makes them unusable.")
            ok = ui.ask_yes_no("Remove %s?" % item["label"], default=False, assume_yes=False)
        else:
            ok = (js and yes) or ui.ask_yes_no("Remove %s?" % item["label"], default=True, assume_yes=yes)
        if not ok:
            kept.append(item["label"])
            continue
        if _remove(item):
            _forget(item)
            removed.append(item["label"])
            if not js:
                ui.ok("Removed %s." % item["label"])
        else:
            kept.append(item["label"])
            if not js:
                ui.warn("Could not remove %s." % item["label"])
    if js:
        ui.print_json({"ok": True, "removed": removed, "kept": kept})
    elif modelfile.me_path().exists():
        ui.info("Your facts in %s were kept. Delete them with: uai me --clear" % modelfile.me_path())
    return 0


def _ours(name, st):
    if ollama.same_model(name, modelfile.MY_AI) and st.get("my_ai"):
        return True
    return any(ollama.same_model(name, r) for r in (st.get("pulled") or []))
