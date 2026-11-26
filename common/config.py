"""Paths and run names for every script in this repository (one place to change them).

Lookup order: the file named in the environment variable MSC_IAP_CONFIG, else <repo>/config.local.yaml (not in
git; your real paths), else <repo>/config.yaml (placeholders). Relative paths resolve against the repo root.

The file is a simple YAML subset (sections, then `key: value` lines; `#` comments; optional quotes). PyYAML is used
if it is installed, but it is not required, so the pinned environments stay unchanged.

Importing never fails on placeholder values: path() returns the path as written. A script that actually reads a
placeholder path fails at that point with a FileNotFoundError naming it; use require() to check up front.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _parse(text):
    try:
        import yaml  # optional
        return yaml.safe_load(text) or {}
    except ImportError:
        pass
    out, section = {}, None
    for raw in text.splitlines():
        line = raw.split(" #")[0].rstrip() if not raw.lstrip().startswith("#") else ""
        if not line.strip():
            continue
        key, _, val = line.strip().partition(":")
        val = val.strip().strip('"').strip("'")
        if not raw.startswith((" ", "\t")):
            section = key
            out[section] = {} if not val else val
        else:
            out.setdefault(section, {})[key] = val
    return out


def _load():
    env = os.environ.get("MSC_IAP_CONFIG")
    for p in ([Path(env)] if env else []) + [ROOT / "config.local.yaml", ROOT / "config.yaml"]:
        if p.is_file():
            return p, _parse(p.read_text(encoding="utf-8"))
    raise FileNotFoundError("no config file found (config.yaml missing from the repository root)")


CONFIG_FILE, CFG = _load()


def _resolve(v):
    p = Path(os.path.expandvars(os.path.expanduser(str(v))))
    return p if p.is_absolute() else ROOT / p


def path(key):
    """Path for `key` in the `paths` section."""
    return _resolve(CFG["paths"][key])


def run(key):
    """Run-folder name for `key` in the `runs` section (the run IDs behind the thesis results)."""
    return str(CFG["runs"][key])


def rel(p):
    """Path for run metadata: relative to the repo root if inside it, else as given (data may live elsewhere)."""
    p = Path(p)
    try:
        return p.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(p)


def is_placeholder(key):
    return str(CFG["paths"][key]).startswith("<")


def require(*keys):
    """Stop with a clear message if any of these paths is still a placeholder or does not exist."""
    bad = [k for k in keys if is_placeholder(k) or not path(k).exists()]
    if bad:
        raise SystemExit(f"Set these paths in {CONFIG_FILE.name} (see config.yaml): {', '.join(bad)}")
