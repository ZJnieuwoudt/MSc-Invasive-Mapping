"""Shared read-only loaders for the Phase 5 thesis figures (v01).

All numbers plotted come from these run folders (read-only):
  STATS  Phase 4 canonical stats run (CIs, pairwise tests, letters in tables_ch3.md / tables_ch4.md)
  IMP    Phase 5 importance_v01 run (RQ1)
  CH4    Phase 3 points run, MNFD MNF-denoise run, DATE date-confound run, RUN16 control_16 run
Letters are parsed from tables_ch3/ch4.md (D10) and cross-checked against pairwise_<F>.csv by check_letters().
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from common import config as C  # noqa: E402

OUT_ROOT = C.path("outputs_dir")
STATS = OUT_ROOT / C.run("stats")
DATE = OUT_ROOT / C.run("date_confound")
DATECI = OUT_ROOT / C.run("date_confound_ci")   # Phase 5: per-date block-bootstrap CIs (all gates PASS)
MNFD = OUT_ROOT / C.run("mnf_denoise")
CH4 = OUT_ROOT / C.run("points_full")
IMP = OUT_ROOT / C.run("importance")          # Phase 5 importance run (all gates PASS)
ICAS = OUT_ROOT / C.run("ica_structure")      # all 30 final-fit ICA components + final-Gini rank
RUN16 = C.path("scoring_dir") / C.run("control16")
FIG_ROOT = C.path("figures_dir")

RAW = "Raw (~5.0nm)"


def read_csv(p, **kw):
    return pd.read_csv(p, float_precision="round_trip", encoding="utf-8", **kw)


_CI = None


def ci_table():
    global _CI
    if _CI is None:
        _CI = read_csv(STATS / "ci_metrics.csv")
    return _CI


def ci(model, rowset="all_rows", metric="BA", cls="all", level="point"):
    c = ci_table()
    r = c[(c.model == model) & (c.rowset == rowset) & (c.metric == metric) & (c["class"] == cls) & (c.level == level)]
    if len(r) != 1:
        raise KeyError(f"ci: {model} / {rowset} / {metric} / {cls} / {level}: {len(r)} rows")
    r = r.iloc[0]
    return float(r.estimate), float(r.ci_lo), float(r.ci_hi)


def pairwise(fam):
    d = read_csv(STATS / f"pairwise_{fam}.csv")
    return d[d.eval_set == "oof"].copy()


def short(lab):
    """Phase 4 table label (stats_tests_v01.short)."""
    return lab.replace("SIM ", "").replace(" (~5.0nm)", "")


# ── Markdown tables ────────────────────────────────────────────────────────────────────────────────────────────────
def md_sections(path):
    """{heading: [DataFrame, ...]} for every '## heading' in a Phase 4 tables_*.md file."""
    out, head, block = {}, None, []
    lines = Path(path).read_text(encoding="utf-8").splitlines() + [""]

    def flush():
        if head is not None and len(block) >= 2:
            cols = [c.strip() for c in block[0].strip("|").split("|")]
            rows = [[c.strip() for c in ln.strip("|").split("|")] for ln in block[2:]]
            out.setdefault(head, []).append(pd.DataFrame(rows, columns=cols))

    for ln in lines:
        if ln.startswith("## "):
            flush()
            block = []
            head = ln[3:].strip()
        elif ln.startswith("|"):
            block.append(ln)
        else:
            flush()
            block = []
    return out


def table(path, heading_prefix, i=0):
    secs = md_sections(path)
    hits = [k for k in secs if k.startswith(heading_prefix)]
    if len(hits) != 1:
        raise KeyError(f"{heading_prefix}: {hits}")
    return secs[hits[0]][i]


def parse_mean_sd(s):
    m = re.match(r"([0-9.]+) ± ([0-9.]+)", s)
    return float(m.group(1)), float(m.group(2))


def parse_f5_cell(s):
    """'0.755 [0.710, 0.790] **ab** (ab)' -> (0.755, 0.710, 0.790, 'ab', 'ab')."""
    m = re.match(r"([0-9.]+) \[([0-9.]+), ([0-9.]+)\] \*\*([a-z]+)\*\* \(([a-z]+)\)", s)
    return float(m.group(1)), float(m.group(2)), float(m.group(3)), m.group(4), m.group(5)


def break_at_windows(wl, *ys, gap_nm=30.0):
    """Insert NaN where consecutive bands are > gap_nm apart, so lines do not bridge the removed windows."""
    wl = np.asarray(wl, dtype=float)
    cut = np.where(np.diff(wl) > gap_nm)[0] + 1
    out = [np.insert(wl, cut, np.nan)]
    for y in ys:
        out.append(np.insert(np.asarray(y, dtype=float), cut, np.nan))
    return out


# ── Letter cross-check (D10) ──────────────────────────────────────────────────────────────────────────────────────
def check_letters(letters, pw, sig_col):
    """letters: {model_label: 'ab'}; pw: pairwise rows of ONE (sub)family/variant; sig_col: sig_mcnemar|sig_boot.
    Shared letter <=> not significant, for every pair. Returns (ok, n_pairs)."""
    n = 0
    for _, r in pw.iterrows():
        a, b = letters[r.model_A], letters[r.model_B]
        share = bool(set(a) & set(b))
        if share == bool(r[sig_col]):
            return False, n
        n += 1
    return True, n


def sig_mark(row):
    """'both' / 'mcnemar' / 'ns' for one pairwise row."""
    if row.sig_mcnemar and row.sig_boot:
        return "both"
    if row.sig_mcnemar:
        return "mcnemar"
    if row.sig_boot:
        return "boot"
    return "ns"
