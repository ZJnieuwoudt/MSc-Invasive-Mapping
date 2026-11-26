"""Phase 4: statistical testing (supervisor item f) for Chapters 3 and 4. No models are trained; inputs read-only.

Run in BioScape_SK_202511 (numpy, scipy, pandas, sklearn only for nothing - stats are in common/stats_v01.py):
    python 06_statistics/stats_tests_v01.py
Writes <outputs_dir>/stats_v01_<timestamp>/ . Exit 0 = all gates passed.

Design (decided 2026-11-19):
  Evaluation set : pooled out-of-fold (every ok row once: cv_k model on fold k, final model on fold 0); holdout
                   (fold 0 only) as an appendix check.
  Unit           : point (mean class probability over a point's rows, argmax; control_16 score_points rule).
  Main test      : McNemar per pair (exact binomial if b + c < 25, else chi2 with Edwards continuity correction);
                   Cochran's Q per (sub)family first (protected: no pair significant if Q p >= 0.05; no Q for F4);
                   Holm within (sub)family; compact letters from these.
  Robustness     : cluster (2 km block) bootstrap, B = 10,000, SEED 42, stratified by fold (blocks are nested in
                   folds), common random numbers (one weight matrix for everything); paired dBA, null-centred
                   two-sided p = (1 + #|d* - d| >= |d|) / (B + 1), 95 % percentile CI; Holm within (sub)family.
  CIs            : same bootstrap, OA / BA / macro-F1 / per-class recall, precision, F1, point level (primary) and
                   row level.
  Ch4 row sets   : one common row set per family (rows valid for every member); points re-aggregated from the
                   remaining rows; F5 / F6 twice: all valid rows, and excluding native_coarser_than_target rows.
"""
import hashlib
import json
import subprocess
import sys
import time
from datetime import datetime
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from common import stats_v01 as S  # noqa: E402
from common import config as C  # noqa: E402

SEED = 42
N_BOOT = 10_000
ALPHA = 0.05
K = 6
CLASS_SHORT = {0: "P", 1: "E", 2: "A", 3: "IF", 4: "FB", 5: "RV"}
PC = [f"prob_{c}" for c in range(K)]

RUN16 = C.path("scoring_dir") / C.run("control16")
SPLIT = C.path("splits_dir") / "split_metadata_v02.json"
OUT_ROOT = C.path("outputs_dir")
CH4 = OUT_ROOT / C.run("points_full")
MNFD = OUT_ROOT / C.run("mnf_denoise")

RAW, STD = "Raw (~5.0nm)", "RF Standard"
RES = ["native", "10m", "20m", "30m", "60m"]
CH4_REPS = ["Raw (~5.0nm)", "PCA", "LDA", "ICA", "MNF", "AB FE all", "SIM S2A-MSI (10)", "SIM S2A-MSI 10m (4)",
            "SIM EnMAP (215)"]
GATES = {}
LOG = []


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.append(s)


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def gate(name, ok, detail=""):
    GATES[name] = {"pass": bool(ok), "detail": detail}
    log(f"GATE [{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))


# ── Load inputs ───────────────────────────────────────────────────────────────────────────────────────────────────
def load():
    t0 = time.time()
    split = json.loads(SPLIT.read_text(encoding="utf-8"))
    rows = pd.DataFrame(split["rows"]).sort_values("row_id").reset_index(drop=True)
    rows["date"] = rows.scid.str[3:11]
    ch3 = pd.read_csv(RUN16 / "predictions.csv.gz", float_precision="round_trip")
    ch4 = pd.read_csv(CH4 / "predictions_rows.csv", float_precision="round_trip")
    mnf = pd.read_csv(MNFD / "predictions_rows.csv.gz", float_precision="round_trip")
    res16 = json.loads((RUN16 / "results.json").read_text(encoding="utf-8"))
    fitrec = json.loads((RUN16 / "fit_records.json").read_text(encoding="utf-8"))
    log(f"loaded inputs in {time.time() - t0:.1f}s: ch3 {ch3.shape}, ch4 {ch4.shape}, mnf {mnf.shape}, rows {rows.shape}")
    return rows, ch3, ch4, mnf, res16, fitrec


class Models:
    """Row-level prediction frames per model, keyed by a display label; every frame indexed by row_id (sorted)."""

    def __init__(self, rows, ch3, ch4, mnf):
        self.rows = rows.set_index("row_id")
        self.frames = {}
        for (rep, cfg), g in ch3.groupby(["representation", "rf_config"], sort=False):
            g = g.set_index("row_id").sort_index()
            self.frames[self.l3(rep, cfg)] = g[["TARGET_FID", "fold", "fit", "true", "pred"] + PC].assign(status="ok")
        for (rep, res), g in ch4.groupby(["representation", "resolution"], sort=False):
            g = g.set_index("row_id").sort_index().rename(columns={"predicted": "pred"})
            self.frames[self.l4(rep, res)] = g[["TARGET_FID", "fold", "fit", "true", "pred", "status"] + PC]
        for (var, k), g in mnf.groupby(["variant", "k"], sort=False):
            g = g.set_index("row_id").sort_index().rename(columns={"predicted": "pred"})
            g = g.assign(fold=self.rows.loc[g.index, "fold"].values, status="ok")
            self.frames[self.lm(var, k)] = g[["TARGET_FID", "fold", "fit", "true", "pred", "status"] + PC]
        self.cache = {}

    @staticmethod
    def l3(rep, cfg=STD):
        return rep if cfg == STD else f"{rep} [{cfg}]"

    @staticmethod
    def l4(rep, res):
        return f"{rep} @ {res}"

    @staticmethod
    def lm(var, k):
        return f"MNF-denoise {var} k={k}"

    def units(self, label, row_ids):
        """Point- and row-level (y_true, y_pred) for a model on a row set. Cached."""
        key = (label, hash(row_ids.tobytes()))
        if key in self.cache:
            return self.cache[key]
        f = self.frames[label].loc[row_ids]
        assert not f[PC].isna().any().any(), f"{label}: missing probabilities in the row set"
        fid, yt, yp = S.point_aggregate(f.TARGET_FID.values, f.true.values.astype(int), f[PC].values)
        out = {"fid": fid, "pt_true": yt, "pt_pred": yp,
               "row_id": f.index.values, "row_true": f.true.values.astype(int), "row_pred": f.pred.values.astype(int)}
        self.cache[key] = out
        return out


# ── Gates on the inputs ───────────────────────────────────────────────────────────────────────────────────────────
def input_gates(M, rows, res16, ch4, mnf_meta):
    all_rows = rows.row_id.values
    ok_once, fit_fold = True, True
    for lab, f in M.frames.items():
        if lab.startswith("MNF-denoise") or " @ " in lab:
            continue
        ok_once &= np.array_equal(f.index.values, all_rows)
        fit_fold &= bool(((f.fit == "final") == (f.fold == 0)).all() and
                         (f[f.fit != "final"].fit.str[2:].astype(int) == f[f.fit != "final"].fold).all())
    gate("Ch3: every model has every ok row exactly once (91 models x 5,911 rows)", ok_once)
    gate("Ch3: fit matches fold (cv_k <-> fold k, final <-> fold 0) => pooled OOF", fit_fold)
    gate("Ch3: fold/true of predictions == split_metadata_v02",
         bool((M.frames[RAW].fold.values == rows.fold.values).all() and
              (M.frames[RAW].true.values == rows.class_id.values).all()))
    # point / row metrics per fit reproduce results.json (all 91 models)
    keys = {"OA": "accuracy", "BA": "balanced_accuracy", "macro_F1": "f1_macro"}
    maxdiff = {"row": 0.0, "point": 0.0}
    n_cmp = 0
    for rep, d in res16.items():
        for cfg, r in d.items():
            f = M.frames[M.l3(rep, cfg)]
            for fit in ["cv1", "cv2", "cv3", "cv4", "final"]:
                g = f[f.fit == fit]
                fid, yt, yp = S.point_aggregate(g.TARGET_FID.values, g.true.values.astype(int), g[PC].values)
                for level, (t, p) in {"row": (g.true.values.astype(int), g.pred.values.astype(int)),
                                      "point": (yt, yp)}.items():
                    TP, T, P = S.block_tables(np.zeros(len(t), int), 1, t, p, K)
                    m = S.metrics_from_counts(TP[0], T[0], P[0])
                    if fit == "final":
                        src = r["test_score"] if level == "row" else r["test_score"]["per_point"]
                        ref = {k: src[v] for k, v in keys.items()}
                    else:
                        src = r["train_score"] if level == "row" else r["train_score"]["per_point"]
                        ref = {k: src[f"{v}_folds"][int(fit[2:]) - 1] for k, v in keys.items()}
                    for k in keys:
                        maxdiff[level] = max(maxdiff[level], abs(float(m[k]) - float(ref[k])))
                        n_cmp += 1
    gate("Ch3: row- and point-level OA/BA/macro-F1 per fit reproduce results.json (91 models x 5 fits)",
         max(maxdiff.values()) <= 1e-12, f"{n_cmp} comparisons, max |diff| row {maxdiff['row']:.2e}, "
                                          f"point {maxdiff['point']:.2e}")
    # Ch4 native == Ch3 (probabilities bit-identical) for the 9 Chapter 4 representations
    same = all(np.array_equal(M.frames[M.l4(r, "native")][PC].values, M.frames[M.l3(r)][PC].values) and
               np.array_equal(M.frames[M.l4(r, "native")].index.values, M.frames[M.l3(r)].index.values)
               for r in CH4_REPS)
    gate("Ch4 native == Ch3 RF Standard (rows, prob_0..5 bit-identical; 9 representations)", same)
    gate("Ch4: every (representation, resolution) has the 5,911 rows",
         all(np.array_equal(M.frames[M.l4(r, s)].index.values, all_rows) for r in CH4_REPS for s in RES))
    gate("MNF denoise: every (variant, k) has the 5,911 rows, fit matches fold",
         all(np.array_equal(f.index.values, all_rows) and bool(((f.fit == "final") == (f.fold == 0)).all())
             for lab, f in M.frames.items() if lab.startswith("MNF-denoise")))
    gate("MNF denoise: run's own baseline gate (baseline == points-mode Raw native)",
         "False" not in str(mnf_meta.get("baseline_equals_points_mode_raw_native")),
         str(mnf_meta.get("baseline_equals_points_mode_raw_native")))


# ── Bootstrap geometry ────────────────────────────────────────────────────────────────────────────────────────────
class Geometry:
    def __init__(self, rows):
        pts = rows.drop_duplicates("TARGET_FID").set_index("TARGET_FID")
        assert (rows.groupby("TARGET_FID").block_id.nunique() == 1).all()
        self.blocks = np.array(sorted(rows.block_id.unique()))
        bidx = {b: i for i, b in enumerate(self.blocks)}
        bf = rows.drop_duplicates("block_id").set_index("block_id").fold
        assert (rows.groupby("block_id").fold.nunique() == 1).all(), "a block spans several folds"
        self.block_fold = bf.loc[self.blocks].values
        self.pt_block = pts.block_id.map(bidx)            # index TARGET_FID
        self.row_block = rows.set_index("row_id").block_id.map(bidx)
        t0 = time.time()
        self.W = S.block_bootstrap_weights(self.block_fold, N_BOOT, SEED)
        log(f"bootstrap weights {self.W.shape} (fold-stratified, SEED {SEED}) in {time.time() - t0:.1f}s; "
            f"blocks per fold {dict(zip(*np.unique(self.block_fold, return_counts=True)))}")
        self.nb = len(self.blocks)

    def tables(self, u, level):
        if level == "point":
            bi = self.pt_block.loc[u["fid"]].values
            return S.block_tables(bi, self.nb, u["pt_true"], u["pt_pred"], K)
        bi = self.row_block.loc[u["row_id"]].values
        return S.block_tables(bi, self.nb, u["row_true"], u["row_pred"], K)


def point_metrics(u):
    TP, T, P = S.block_tables(np.zeros(len(u["pt_true"]), int), 1, u["pt_true"], u["pt_pred"], K)
    return S.metrics_from_counts(TP[0], T[0], P[0])


# ── Family runner ─────────────────────────────────────────────────────────────────────────────────────────────────
def run_family(M, G, fam, sub, variant, labels, kind, row_ids, eval_set, contrasts=None, baseline=None):
    """kind: 'all_pairs' | 'vs_baseline' | 'contrasts'. Returns (pairwise df, omnibus dict, {label: units})."""
    if eval_set == "holdout":
        row_ids = row_ids[M.rows.loc[row_ids, "fold"].values == 0]
    U = {lab: M.units(lab, row_ids) for lab in dict.fromkeys(labels)}
    fids = next(iter(U.values()))["fid"]
    assert all(np.array_equal(u["fid"], fids) for u in U.values())
    C = {lab: u["pt_true"] == u["pt_pred"] for lab, u in U.items()}
    if kind == "all_pairs":
        pairs = list(combinations(labels, 2))
    elif kind == "vs_baseline":
        pairs = [(baseline, lab) for lab in labels if lab != baseline]
    else:
        pairs = contrasts
    om = {"family": fam, "subfamily": sub, "variant": variant, "eval_set": eval_set, "k_models": len(labels),
          "n_points": len(fids), "n_rows": len(row_ids), "n_pairs": len(pairs)}
    if kind != "contrasts":
        q = S.cochran_q(np.column_stack([C[lab] for lab in labels]))
        om.update({"Q": q["Q"], "Q_df": q["df"], "Q_p": q["p"], "Q_sig": q["p"] < ALPHA})
    else:
        om.update({"Q": np.nan, "Q_df": np.nan, "Q_p": np.nan, "Q_sig": np.nan})
    tabs = {lab: G.tables(U[lab], "point") for lab in U}
    bm = {lab: S.boot_metrics(G.W, tabs[lab]) for lab in U}
    est = {lab: point_metrics(U[lab]) for lab in U}
    recs = []
    for a, b in pairs:
        mc = S.mcnemar(C[a], C[b])
        tb = S.paired_boot_test(est[a]["BA"], est[b]["BA"], bm[a]["BA"], bm[b]["BA"])
        to = S.paired_boot_test(est[a]["OA"], est[b]["OA"], bm[a]["OA"], bm[b]["OA"])
        recs.append({"family": fam, "subfamily": sub, "variant": variant, "eval_set": eval_set,
                     "model_A": a, "model_B": b, "n_points": len(fids), "n_rows": len(row_ids),
                     "OA_A": est[a]["OA"], "OA_B": est[b]["OA"], "dOA": to["delta"],
                     "dOA_ci_lo": to["ci_lo"], "dOA_ci_hi": to["ci_hi"],
                     "BA_A": est[a]["BA"], "BA_B": est[b]["BA"], "dBA": tb["delta"],
                     "dBA_ci_lo": tb["ci_lo"], "dBA_ci_hi": tb["ci_hi"],
                     "mcnemar_b": mc["b"], "mcnemar_c": mc["c"], "mcnemar_method": mc["method"],
                     "mcnemar_stat": mc["statistic"], "mcnemar_p": mc["p"], "boot_p": tb["p"]})
    df = pd.DataFrame(recs)
    df["mcnemar_p_holm"] = S.holm(df.mcnemar_p.values)
    df["boot_p_holm"] = S.holm(df.boot_p.values)
    q_ok = True if kind == "contrasts" else bool(om["Q_sig"])
    df["Q_gate_passed"] = q_ok
    df["sig_mcnemar"] = (df.mcnemar_p_holm < ALPHA) & q_ok
    df["sig_boot"] = df.boot_p_holm < ALPHA
    df["disagree"] = df.sig_mcnemar != df.sig_boot
    if kind == "all_pairs":
        oa_order = sorted(labels, key=lambda l: -est[l]["OA"])
        ba_order = sorted(labels, key=lambda l: -est[l]["BA"])
        Lm = S.cld(oa_order, [(r.model_A, r.model_B) for r in df.itertuples() if r.sig_mcnemar])
        Lb = S.cld(ba_order, [(r.model_A, r.model_B) for r in df.itertuples() if r.sig_boot])
        om["letters_mcnemar"] = json.dumps(Lm, ensure_ascii=False)
        om["letters_boot"] = json.dumps(Lb, ensure_ascii=False)
    return df, om, U, est, bm


# ── Families ──────────────────────────────────────────────────────────────────────────────────────────────────────
def removed_features(fitrec, base, key):
    return any(len(fitrec[base][f][key]) < fitrec[base][f]["representation_output_features"]
               for f in ["cv1", "cv2", "cv3", "cv4", "final"])


def family_specs(M, fitrec, rows):
    all_rows = rows.row_id.values
    L3, L4, LM = M.l3, M.l4, M.lm
    specs = []
    specs.append(dict(fam="F1", sub="representations", variant="all", kind="all_pairs", rows=all_rows,
                      labels=[L3(r) for r in [RAW, "PCA", "LDA", "ICA", "MNF", "AB FE all"]]))
    ds = ["DS×2 (~10.0nm)", "DS×4 (~20.0nm)", "DS×8 (~40.1nm)", "SIM DS×16 (~80.1nm)", "SIM DS×32 (~160.3nm)"]
    specs.append(dict(fam="F2", sub="Raw vs DSxN", variant="all", kind="vs_baseline", rows=all_rows,
                      baseline=L3(RAW), labels=[L3(RAW)] + [L3(d) for d in ds]))
    for rep in ["PCA", "LDA", "ICA", "MNF"]:
        specs.append(dict(fam="F2b", sub=f"{rep} vs {rep}+DSxN", variant="all", kind="vs_baseline", rows=all_rows,
                          baseline=L3(rep), labels=[L3(rep)] + [L3(f"{rep}+{d}") for d in ds[:3]]))
    specs.append(dict(fam="F3a", sub="sensors on bands", variant="all", kind="all_pairs", rows=all_rows,
                      labels=[L3(r) for r in [RAW, "SIM EnMAP (215)", "SIM S2A-MSI (10)", "SIM S2A-MSI 10m (4)"]]))
    specs.append(dict(fam="F3b", sub="sensors + LDA", variant="all", kind="all_pairs", rows=all_rows,
                      labels=[L3(r) for r in ["LDA", "SIM LDA+EnMAP (215)", "SIM LDA+S2A-MSI (10)",
                                              "SIM LDA+S2A-MSI 10m (4)"]]))
    # F4 item h ablation contrasts (23)
    B = "AB bands (369)"
    CH = ["AB CHa r0.99", "AB CHb r0.99", "AB CHc r0.99"]
    CHFE = ["AB CHa r0.99+FE all", "AB CHb r0.99+FE all", "AB CHc r0.99+FE all"]
    con = [(L3(B), L3(c)) for c in CH] + [(L3(CH[0]), L3(CH[1]))] + [(L3("AB FE all"), L3("AB LDA"))]
    con += [(L3("AB FE all"), L3(c)) for c in CHFE]
    bases = [B] + CH + ["AB PCA", "AB LDA", "AB ICA", "AB MNF", "AB FE all"] + CHFE
    bor = [b for b in bases if removed_features(fitrec, b, "boruta_indices")]
    top = [b for b in bases if removed_features(fitrec, b, "top_feature_indices")]
    gate("F4: Boruta removed features for exactly the 6 expected bases",
         bor == [B, "AB ICA", "AB FE all"] + CHFE, str(bor))
    gate("F4: Top-10 removed features for exactly the 9 expected bases",
         top == [B] + CH + ["AB ICA", "AB FE all"] + CHFE, str(top))
    con += [(L3(b, "RF Boruta"), L3(b)) for b in bor] + [(L3(b, "RF Top Features"), L3(b)) for b in top]
    labs = list(dict.fromkeys([x for p in con for x in p]))
    specs.append(dict(fam="F4", sub="item h ablation", variant="all", kind="contrasts", rows=all_rows,
                      labels=labs, contrasts=con))
    # Ch4 row sets
    st = {(r, s): M.frames[L4(r, s)].status for r in CH4_REPS for s in RES}

    def rowset(members, excl_nc):
        bad = np.zeros(len(all_rows), bool)
        for r, s in members:
            v = st[(r, s)].loc[all_rows].values
            bad |= v == "coarse_invalid"
            if excl_nc:
                bad |= v == "native_coarser_than_target"
        return all_rows[~bad]

    for variant, excl in [("all_valid", False), ("excl_native_coarser", True)]:
        for rep in CH4_REPS:
            mem = [(rep, s) for s in RES]
            specs.append(dict(fam="F5", sub=rep, variant=variant, kind="all_pairs", rows=rowset(mem, excl),
                              labels=[L4(r, s) for r, s in mem]))
        mem = [("SIM S2A-MSI 10m (4)", "10m"), ("SIM S2A-MSI (10)", "20m"), ("SIM EnMAP (215)", "30m"),
               (RAW, "native"), ("LDA", "native")]
        specs.append(dict(fam="F6", sub="sensors at natural pairing", variant=variant, kind="all_pairs",
                          rows=rowset(mem, excl), labels=[L4(r, s) for r, s in mem]))
    specs.append(dict(fam="F7", sub="MNF denoising B vs baseline", variant="all", kind="vs_baseline", rows=all_rows,
                      baseline=L3(RAW), labels=[L3(RAW)] + [LM("B", k) for k in [5, 10, 20, 40, 108]]))
    return specs


# ── CIs ───────────────────────────────────────────────────────────────────────────────────────────────────────────
def ci_rows(G, label, fam_tag, U, level):
    TP, T, P = G.tables(U, level)
    est = S.metrics_from_counts(TP.sum(0), T.sum(0), P.sum(0))
    bm = S.boot_metrics(G.W, (TP, T, P))
    out = []
    for m in ["OA", "BA", "macro_F1"]:
        lo, hi = S.percentile_ci(bm[m])
        out.append({"model": label, "rowset": fam_tag, "level": level, "metric": m, "class": "all",
                    "estimate": float(est[m]), "ci_lo": lo, "ci_hi": hi})
    for m in ["recall", "precision", "F1"]:
        for c in range(K):
            lo, hi = S.percentile_ci(bm[m][:, c])
            out.append({"model": label, "rowset": fam_tag, "level": level, "metric": m, "class": CLASS_SHORT[c],
                        "estimate": float(est[m][c]), "ci_lo": lo, "ci_hi": hi})
    return out


def confusion(U, level):
    t, p = (U["pt_true"], U["pt_pred"]) if level == "point" else (U["row_true"], U["row_pred"])
    cm = np.zeros((K, K), int)
    np.add.at(cm, (t, p), 1)
    return cm


# ── Fold mean ± SD (descriptive headline, row level, cv1-4) ───────────────────────────────────────────────────────
def fold_mean_sd(M, label, row_ids):
    f = M.frames[label].loc[row_ids]
    vals = []
    for k in [1, 2, 3, 4]:
        g = f[f.fold == k]
        TP, T, P = S.block_tables(np.zeros(len(g), int), 1, g.true.values.astype(int), g.pred.values.astype(int), K)
        vals.append(float(S.metrics_from_counts(TP[0], T[0], P[0])["BA"]))
    return float(np.mean(vals)), float(np.std(vals, ddof=1))


# ── Seed-noise pairs ──────────────────────────────────────────────────────────────────────────────────────────────
def seed_noise(M, G, fitrec, rows):
    out = []
    all_rows = rows.row_id.values
    for base in ["AB PCA", "AB LDA", "AB MNF"]:
        a, b = M.l3(base, "RF Top Features"), M.l3(base)
        fa, fb = M.frames[a], M.frames[b]
        per_fit = {}
        for fit in ["cv1", "cv2", "cv3", "cv4", "final"]:
            idx = fitrec[base][fit]["top_feature_indices"]
            n_out = fitrec[base][fit]["representation_output_features"]
            same_set = sorted(idx) == list(range(n_out))
            identity = idx == list(range(n_out))
            ndiff = int((fa[fa.fit == fit].pred.values != fb[fb.fit == fit].pred.values).sum())
            per_fit[fit] = {"same_feature_set": same_set, "identity_order": identity, "order": idx, "n_row_pred_diff": ndiff}
        df, om, U, est, bm = run_family(M, G, "seed-noise", base, "all", [a, b], "all_pairs", all_rows, "oof")
        r = df.iloc[0]
        out.append({"base": base, "per_fit": per_fit,
                    "explained": all(v["same_feature_set"] and ((v["n_row_pred_diff"] == 0) == v["identity_order"])
                                     for v in per_fit.values()),
                    "dBA_point": r.dBA, "dBA_ci": [r.dBA_ci_lo, r.dBA_ci_hi], "dOA_point": r.dOA,
                    "mcnemar_p": r.mcnemar_p, "boot_p": r.boot_p, "BA_A": r.BA_A, "BA_B": r.BA_B,
                    "cv_BA_sd_std": fold_mean_sd(M, b, all_rows)[1]})
    return out


# ── Markdown helpers ──────────────────────────────────────────────────────────────────────────────────────────────
def f3(x):
    return f"{x:.3f}"


def ci_str(est, lo, hi):
    return f"{est:.3f} [{lo:.3f}, {hi:.3f}]"


def pfmt(p):
    return "<0.0001" if p < 1e-4 else f"{p:.4f}"


def short(lab):
    return lab.replace("SIM ", "").replace(" (~5.0nm)", "")


def main():
    t_start = time.time()
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = OUT_ROOT / f"stats_v01_{ts}"
    out.mkdir(parents=True, exist_ok=False)
    rows, ch3, ch4, mnf, res16, fitrec = load()
    mnf_meta = json.loads((MNFD / "run_metadata.json").read_text(encoding="utf-8"))
    M = Models(rows, ch3, ch4, mnf)
    del ch3, mnf
    input_gates(M, rows, res16, ch4, mnf_meta)
    G = Geometry(rows)
    specs = family_specs(M, fitrec, rows)

    all_pw, all_om, ci_out, cm_out, rowcounts = [], [], [], [], []
    ci_done = set()
    est_store = {}
    for sp in specs:
        for ev in ["oof", "holdout"]:
            t0 = time.time()
            df, om, U, est, bm = run_family(M, G, sp["fam"], sp["sub"], sp["variant"], sp["labels"], sp["kind"],
                                            sp["rows"], ev, contrasts=sp.get("contrasts"), baseline=sp.get("baseline"))
            all_pw.append(df)
            all_om.append(om)
            log(f"{sp['fam']:4s} {sp['sub'][:34]:34s} {sp['variant']:20s} {ev:7s} pts {om['n_points']:5d} rows "
                f"{om['n_rows']:5d} Q_p {om.get('Q_p', float('nan')):.2e} sigMc {int(df.sig_mcnemar.sum())}/"
                f"{len(df)} sigBoot {int(df.sig_boot.sum())} disagree {int(df.disagree.sum())} ({time.time() - t0:.1f}s)")
            if ev != "oof":
                continue
            rowcounts.append({"family": sp["fam"], "subfamily": sp["sub"], "variant": sp["variant"],
                              "n_rows": om["n_rows"], "n_points": om["n_points"],
                              "rows_dropped": len(rows) - om["n_rows"],
                              "points_dropped": rows.TARGET_FID.nunique() - om["n_points"]})
            tag = f"{sp['fam']}:{sp['variant']}" if sp["fam"] in ("F5", "F6") else "all_rows"
            for lab in U:
                est_store[(sp["fam"], sp["sub"], sp["variant"], lab)] = est[lab]
                key = (lab, tag)
                if key in ci_done:
                    continue
                ci_done.add(key)
                for level in ["point", "row"]:
                    ci_out += ci_rows(G, lab, tag, U[lab], level)
                if sp["fam"] in ("F1", "F6"):
                    for level in ["point", "row"]:
                        cm = confusion(U[lab], level)
                        rn = cm / cm.sum(1, keepdims=True)
                        for i in range(K):
                            for j in range(K):
                                cm_out.append({"family": sp["fam"], "variant": sp["variant"], "model": lab,
                                               "level": level, "true": CLASS_SHORT[i], "pred": CLASS_SHORT[j],
                                               "count": int(cm[i, j]), "row_norm": float(rn[i, j])})

    pw = pd.concat(all_pw, ignore_index=True)
    om = pd.DataFrame(all_om)
    ci = pd.DataFrame(ci_out)
    cmdf = pd.DataFrame(cm_out)
    rc = pd.DataFrame(rowcounts)
    oof = pw[pw.eval_set == "oof"]
    for fam, g in oof.groupby("family", sort=False):
        g.to_csv(out / f"pairwise_{fam}.csv", index=False)
    pw[pw.eval_set == "holdout"].to_csv(out / "holdout_check.csv", index=False)
    om.to_csv(out / "omnibus.csv", index=False)
    ci.to_csv(out / "ci_metrics.csv", index=False)
    cmdf.to_csv(out / "confusion_F1_F6.csv", index=False)
    rc.to_csv(out / "row_counts_per_family.csv", index=False)

    # OOF vs holdout agreement on significance
    ho = pw[pw.eval_set == "holdout"].set_index(["family", "subfamily", "variant", "model_A", "model_B"])
    oo = oof.set_index(["family", "subfamily", "variant", "model_A", "model_B"])
    cmp_ho = oo[["dBA", "sig_mcnemar", "sig_boot"]].join(ho[["dBA", "sig_mcnemar", "sig_boot"]], rsuffix="_holdout")
    cmp_ho.reset_index().to_csv(out / "oof_vs_holdout_significance.csv", index=False)

    # D4 consequence: native point predictions that change under the Ch4 row sets vs Ch3 (all rows)
    all_rows = rows.row_id.values
    d4 = []
    for sp in specs:
        if sp["fam"] not in ("F5", "F6"):
            continue
        for lab in sp["labels"]:
            if not lab.endswith("@ native"):
                continue
            rep = lab.split(" @ ")[0]
            u_full = M.units(M.l3(rep), all_rows)
            u_sub = M.units(lab, sp["rows"])
            full = pd.Series(u_full["pt_pred"], index=u_full["fid"]).loc[u_sub["fid"]]
            d4.append({"family": sp["fam"], "subfamily": sp["sub"], "variant": sp["variant"], "model": lab,
                       "n_points": len(u_sub["fid"]),
                       "n_points_pred_changed_vs_ch3": int((full.values != u_sub["pt_pred"]).sum())})
    pd.DataFrame(d4).to_csv(out / "d4_native_point_changes.csv", index=False)

    sn = seed_noise(M, G, fitrec, rows)
    (out / "seed_noise.json").write_text(json.dumps(sn, indent=2, default=float), encoding="utf-8")
    gate("Seed-noise pairs: same feature set, permuted columns; zero prediction differences iff identity order",
         all(s["explained"] for s in sn))

    # descriptive fold mean ± SD (row level, cv1-4) for every model used
    fms = {}
    for sp in specs:
        for lab in sp["labels"]:
            fms[(lab, sp["fam"], sp["variant"])] = fold_mean_sd(M, lab, sp["rows"])

    write_tables(out, specs, oof, om, ci, cmdf, rc, fms, sn, pd.DataFrame(d4))

    meta = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "script": "Pipeline_continuity_tests/Phase4/stats_tests_v01.py", "script_md5": md5(Path(__file__)),
        "stats_module": "common/stats_v01.py", "stats_md5": md5(REPO / "common" / "stats_v01.py"),
        "stats_tests": "common/test_stats_v01.py", "stats_tests_md5": md5(REPO / "tests" / "test_stats_v01.py"),
        "git_commit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip(),
        "git_note": "stats_v01.py / stats_tests_v01.py were untracked (uncommitted) at run time; md5s identify them",
        "SEED": SEED, "n_boot": N_BOOT, "alpha": ALPHA,
        "cluster_unit": "2 km square block (split_metadata_v02 block_id; 410 blocks)",
        "bootstrap_strata": "fold (blocks nested in folds; per-fold block counts kept fixed)",
        "bootstrap_p": "null-centred two-sided: (1 + #{|d* - d_hat| >= |d_hat|}) / (B + 1); CI = 2.5/97.5 percentiles",
        "common_random_numbers": "one weight matrix (B x 410) for every model, family and eval set",
        "mcnemar": "point level; exact binomial if b + c < 25 else chi2 with Edwards continuity correction",
        "omnibus": "Cochran's Q per (sub)family (not F4); protected: no McNemar pair significant if Q p >= 0.05",
        "multiplicity": "Holm within each (sub)family, separately for McNemar and bootstrap",
        "letters": "compact letter display (Piepho 2004) from McNemar Holm + Q gate; ordered by point OA (McNemar) / BA (boot)",
        "evaluation_set": "pooled out-of-fold (cv_k on fold k, final on fold 0); holdout (fold 0) as check",
        "unit": "point: mean class probability over the point's rows, argmax (control_16 score_points)",
        "ch4_rowsets": "one common row set per family; rows dropped then points re-aggregated; F5/F6 x {all_valid, excl_native_coarser}",
        "row_counts_per_family": rc.to_dict(orient="records"),
        "inputs": {
            "ch3_predictions": str(RUN16 / "predictions.csv.gz"), "ch3_predictions_md5": md5(RUN16 / "predictions.csv.gz"),
            "ch3_results_md5": md5(RUN16 / "results.json"), "ch3_fit_records_md5": md5(RUN16 / "fit_records.json"),
            "ch4_predictions": str(CH4 / "predictions_rows.csv"), "ch4_predictions_md5": md5(CH4 / "predictions_rows.csv"),
            "mnf_predictions": str(MNFD / "predictions_rows.csv.gz"), "mnf_predictions_md5": md5(MNFD / "predictions_rows.csv.gz"),
            "split": str(SPLIT), "split_md5": md5(SPLIT)},
        "gates": GATES,
        "versions": {"python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__,
                     "scipy": __import__("scipy").__version__},
        "minutes": round((time.time() - t_start) / 60, 2),
    }
    (out / "run_metadata.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    (out / "run_log.txt").write_text("\n".join(LOG), encoding="utf-8")
    n_fail = sum(not g["pass"] for g in GATES.values())
    log(f"\nOUTPUT {out}\n{len(GATES) - n_fail}/{len(GATES)} gates PASS; {meta['minutes']} min")
    (out / "run_log.txt").write_text("\n".join(LOG), encoding="utf-8")
    sys.exit(1 if n_fail else 0)


# ── Thesis-ready tables ───────────────────────────────────────────────────────────────────────────────────────────
def write_tables(out, specs, oof, om, ci, cmdf, rc, fms, sn, d4):
    def cival(lab, tag, metric, level="point", cls="all"):
        r = ci[(ci.model == lab) & (ci.rowset == tag) & (ci.level == level) & (ci.metric == metric) & (ci["class"] == cls)]
        r = r.iloc[0]
        return ci_str(r.estimate, r.ci_lo, r.ci_hi)

    def omrow(sp):
        return om[(om.family == sp["fam"]) & (om.subfamily == sp["sub"]) & (om.variant == sp["variant"])
                  & (om.eval_set == "oof")].iloc[0]

    def tag_of(sp):
        return f"{sp['fam']}:{sp['variant']}" if sp["fam"] in ("F5", "F6") else "all_rows"

    def letters_table(sp, L):
        o = omrow(sp)
        Lm, Lb = json.loads(o.letters_mcnemar), json.loads(o.letters_boot)
        tag = tag_of(sp)
        L.append(f"Cochran's Q = {o.Q:.2f} (df {int(o.Q_df)}), p = {pfmt(o.Q_p)}; n = {o.n_points} points / "
                 f"{o.n_rows} rows (pooled OOF).\n")
        L.append("| Model | CV BA mean ± SD (rows, cv1–4) | OA [95 % CI] | BA [95 % CI] | macro-F1 [95 % CI] | "
                 "Letters (McNemar) | Letters (boot BA) |")
        L.append("|---|---|---|---|---|---|---|")
        order = sorted(sp["labels"], key=lambda l: Lm[l])
        for lab in order:
            m, s = fms[(lab, sp["fam"], sp["variant"])]
            L.append(f"| {short(lab)} | {m:.3f} ± {s:.3f} | {cival(lab, tag, 'OA')} | {cival(lab, tag, 'BA')} | "
                     f"{cival(lab, tag, 'macro_F1')} | {Lm[lab]} | {Lb[lab]} |")
        L.append("")

    def baseline_table(sp, L):
        o = omrow(sp)
        g = oof[(oof.family == sp["fam"]) & (oof.subfamily == sp["sub"]) & (oof.variant == sp["variant"])]
        tag = tag_of(sp)
        L.append(f"Cochran's Q = {o.Q:.2f} (df {int(o.Q_df)}), p = {pfmt(o.Q_p)}; n = {o.n_points} points. "
                 f"Baseline: **{short(sp['baseline'])}** (CV BA {fms[(sp['baseline'], sp['fam'], sp['variant'])][0]:.3f}"
                 f" ± {fms[(sp['baseline'], sp['fam'], sp['variant'])][1]:.3f}; point BA {cival(sp['baseline'], tag, 'BA')}).\n")
        L.append("| Model | CV BA mean ± SD | BA [95 % CI] | ΔOA vs baseline | McNemar p (Holm) | McNemar | "
                 "ΔBA vs baseline [95 % CI] | boot p (Holm) | boot | disagree |")
        L.append("|---|---|---|---|---|---|---|---|---|---|")
        for r in g.itertuples():
            lab = r.model_B
            m, s = fms[(lab, sp["fam"], sp["variant"])]
            # delta reported as model - baseline
            L.append(f"| {short(lab)} | {m:.3f} ± {s:.3f} | {cival(lab, tag, 'BA')} | {-r.dOA:+.3f} | "
                     f"{pfmt(r.mcnemar_p_holm)} | {'✱' if r.sig_mcnemar else 'ns'} | "
                     f"{-r.dBA:+.3f} [{-r.dBA_ci_hi:+.3f}, {-r.dBA_ci_lo:+.3f}] | {pfmt(r.boot_p_holm)} | "
                     f"{'✱' if r.sig_boot else 'ns'} | {'**yes**' if r.disagree else ''} |")
        L.append("")

    def pair_table(g, L):
        L.append("| A | B | ΔOA (A−B) | b / c | McNemar p (raw / Holm) | McNemar | ΔBA (A−B) [95 % CI] | "
                 "boot p (raw / Holm) | boot | disagree |")
        L.append("|---|---|---|---|---|---|---|---|---|---|")
        for r in g.itertuples():
            L.append(f"| {short(r.model_A)} | {short(r.model_B)} | {r.dOA:+.3f} | {r.mcnemar_b} / {r.mcnemar_c} | "
                     f"{pfmt(r.mcnemar_p)} / {pfmt(r.mcnemar_p_holm)} | {'✱' if r.sig_mcnemar else 'ns'} | "
                     f"{r.dBA:+.3f} [{r.dBA_ci_lo:+.3f}, {r.dBA_ci_hi:+.3f}] | {pfmt(r.boot_p)} / {pfmt(r.boot_p_holm)} | "
                     f"{'✱' if r.sig_boot else 'ns'} | {'**yes**' if r.disagree else ''} |")
        L.append("")

    # Chapter 3
    L = ["# Phase 4 tables — Chapter 3 (pooled out-of-fold, point level)\n",
         "Letters: models sharing a letter are not significantly different at α = 0.05 (Holm within the family; "
         "McNemar letters additionally require Cochran's Q p < 0.05). ✱ = significant after Holm; ns = not. "
         "CIs: 2 km block bootstrap, B = 10,000, fold-stratified, SEED 42.\n"]
    titles = {"F1": "F1 — Representations at native", "F2": "F2 — Spectral downsampling (Raw vs DS×N)",
              "F2b": "F2b — Representation vs its own DS×2/4/8", "F3a": "F3a — Sensors on bands",
              "F3b": "F3b — Sensors + LDA", "F4": "F4 — Item h ablation (23 contrasts)"}
    for sp in specs:
        if sp["fam"] not in titles:
            continue
        L.append(f"## {titles[sp['fam']]}" + (f": {sp['sub']}" if sp["fam"] == "F2b" else "") + "\n")
        if sp["kind"] == "all_pairs":
            letters_table(sp, L)
            pair_table(oof[(oof.family == sp["fam"]) & (oof.subfamily == sp["sub"])], L)
        elif sp["kind"] == "vs_baseline":
            baseline_table(sp, L)
        else:
            pair_table(oof[oof.family == "F4"], L)
    L.append("## Seed noise (descriptive): identical feature sets, permuted column order\n")
    L.append("| Base | per-fit order (cv1…final) | BA Standard | BA permuted | ΔBA [95 % CI] | McNemar p | boot p |")
    L.append("|---|---|---|---|---|---|---|")
    for s in sn:
        L.append(f"| {s['base']} | {'; '.join(str(v['order']) + (' (=)' if v['identity_order'] else '') for v in s['per_fit'].values())} | "
                 f"{s['BA_B']:.3f} | {s['BA_A']:.3f} | {s['dBA_point']:+.3f} [{s['dBA_ci'][0]:+.3f}, {s['dBA_ci'][1]:+.3f}] | "
                 f"{pfmt(s['mcnemar_p'])} | {pfmt(s['boot_p'])} |")
    L.append("")
    (out / "tables_ch3.md").write_text("\n".join(L), encoding="utf-8")

    # Chapter 4
    L = ["# Phase 4 tables — Chapter 4 (pooled out-of-fold, point level)\n",
         "Ch3 and Ch4 share identical rows (native Ch4 == Ch3 bit-identically), so every resolution comparison is "
         "paired. Row sets: one common set per family; points re-aggregated from the remaining rows.\n"]
    for variant in ["all_valid", "excl_native_coarser"]:
        L.append(f"## F5 — Resolution per representation, variant `{variant}` (all 10 pairs, Holm over 10)\n")
        L.append("Cell = point BA [95 % CI] and McNemar letters (boot-BA letters in brackets). Letters are "
                 "per representation (row).\n")
        L.append("| Representation | n points | Q p | " + " | ".join(RES) + " |")
        L.append("|---|---|---|" + "---|" * len(RES))
        for sp in [s for s in specs if s["fam"] == "F5" and s["variant"] == variant]:
            o = omrow(sp)
            Lm, Lb = json.loads(o.letters_mcnemar), json.loads(o.letters_boot)
            cells = []
            for lab in sp["labels"]:
                r = ci[(ci.model == lab) & (ci.rowset == tag_of(sp)) & (ci.level == "point") & (ci.metric == "BA")].iloc[0]
                cells.append(f"{r.estimate:.3f} [{r.ci_lo:.3f}, {r.ci_hi:.3f}] **{Lm[lab]}** ({Lb[lab]})")
            L.append(f"| {short(sp['sub'])} | {o.n_points} | {pfmt(o.Q_p)} | " + " | ".join(cells) + " |")
        L.append("")
        L.append(f"### F5 native vs coarser — pairwise detail (`{variant}`)\n")
        g = oof[(oof.family == "F5") & (oof.variant == variant) & oof.model_A.str.endswith("@ native")]
        pair_table(g, L)
    for variant in ["all_valid", "excl_native_coarser"]:
        sp = [s for s in specs if s["fam"] == "F6" and s["variant"] == variant][0]
        L.append(f"## F6 — Sensors at their natural pairing, variant `{variant}`\n")
        letters_table(sp, L)
        pair_table(oof[(oof.family == "F6") & (oof.variant == variant)], L)
    sp = [s for s in specs if s["fam"] == "F7"][0]
    L.append("## F7 — MNF denoising, variant B vs baseline (Raw, native)\n")
    baseline_table(sp, L)
    L.append("## Row counts per family (pooled OOF)\n")
    L.append("| " + " | ".join(rc.columns) + " |")
    L.append("|" + "---|" * len(rc.columns))
    for r in rc.itertuples(index=False):
        L.append("| " + " | ".join(str(v) for v in r) + " |")
    L.append("\n## D4: native point predictions that change under the Ch4 row set (vs Ch3, all rows)\n")
    L.append(d4.to_string(index=False))
    (out / "tables_ch4.md").write_text("\n".join(L), encoding="utf-8")

    # confusion matrices (markdown, point level, row-normalised + counts)
    L = ["# Confusion matrices, point level (pooled OOF). Rows = true, columns = predicted. "
         "Cell = row-normalised % (count).\n"]
    for (fam, variant, model), g in cmdf[cmdf.level == "point"].groupby(["family", "variant", "model"], sort=False):
        L.append(f"## {fam} {variant} — {model}\n")
        L.append("| true \\ pred | " + " | ".join(CLASS_SHORT.values()) + " |")
        L.append("|---|" + "---|" * K)
        for t in CLASS_SHORT.values():
            q = g[g["true"] == t].set_index("pred")
            L.append(f"| {t} | " + " | ".join(f"{100 * q.loc[p, 'row_norm']:.1f} ({q.loc[p, 'count']})"
                                             for p in CLASS_SHORT.values()) + " |")
        L.append("")
    (out / "confusion_F1_F6.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
