"""Phase 5 / RQ1 — importance and loadings by wavelength (supervisor items l, q; tracker C15). v01.

Read-only on every run folder. Writes one new run folder:
    <outputs_dir>/importance_v01_<timestamp>/

Inputs (canonical control_16 run, commit 6a3bf3a):
  - final-fit Pipelines           control_16 .../pipelines/<variant>/RF_Standard.joblib
  - per-fold Pipelines (cv1-4)    control_16 ..._fold_pipelines_v01/pipelines/cvk/<variant>/RF_Standard.joblib
  - final / per-fold transformers control_16 .../transformers/*.joblib, .../folds/cvk/transformers/*.joblib
  - spectra                       training_table_v05 rows listed in split_metadata_v02 (5,911 ok rows), through
                                  common.preprocessing.preprocess_spectra (the only pre-processing path)

Decisions (agreed with the user, Phase 5 plan):
  D2  RF importance by wavelength, Raw model (369 bands): Gini (5 fits) + permutation importance on each fit's own
      out-of-fold rows (cvk -> fold k, final -> fold 0 / holdout); metric = drop in ROW-level balanced accuracy.
      (i) single band and (ii) fixed contiguous 25 nm groups that never cross a removed window. 10 repeats, SEED 42.
      The same 10 row permutations are used for every band / group of a fit (common random numbers).
  D3  Gini mean ± SD over cv1-4 + final; gate: final == control_16 importance_by_wavelength.csv.
  D4  Structure correlations (Pearson r between each band and the component score, on all 5,911 ok rows) for the
      main figure; raw coefficients (LDA scalings_, PCA components_, MNF components_, ICA unmixing components_) for
      the appendix. Signs of every fit aligned to the final fit (sign of the score correlation).
  D5  ICA: top-4 components of the ICA inside AB FE all, ranked by mean Gini over the 5 fits after matching each
      fit's ICA components to the final fit's (Hungarian assignment on |r| between component scores, all ok rows).
  D6  AB FE all (44 features): Gini + single-feature permutation + by-source block permutation (PCA/LDA/ICA/MNF).
  A4  Class mean spectra ± SD (row level, all ok rows).

Run in BioScape_SK_202511:  python importance_v01.py [--smoke]
  --smoke: one fit (cv1), 2 repeats, writes to importance_v01_smoke_<ts>.
"""
import argparse
import hashlib
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import balanced_accuracy_score

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from common import preprocessing as PP  # noqa: E402
from common import config as C  # noqa: E402

SEED = 42
N_REPEATS = 10
GROUP_NM = 25.0
K = 6
PC = [f"prob_{c}" for c in range(K)]
FITS = ["cv1", "cv2", "cv3", "cv4", "final"]

RUN16 = C.path("scoring_dir") / C.run("control16")
FOLDP = C.path("scoring_dir") / C.run("fold_pipelines")
SPLIT = C.path("splits_dir") / "split_metadata_v02.json"
TABLE = C.path("tables_dir") / "training_table_v05_20261118.csv"
OUT_ROOT = C.path("outputs_dir")

RAW_LABEL = "Raw (~5.0nm)"
VARIANT_DIR = {"Raw": "Raw_5.0nm", "FE": "AB_FE_all"}
REP_LABEL = {"Raw": "Raw (~5.0nm)", "FE": "AB FE all"}

GATES, LOG = {}, []


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.append(s)


def gate(name, ok, detail=""):
    GATES[name] = {"pass": bool(ok), "detail": detail}
    log(f"GATE [{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
    if not ok:
        raise SystemExit(f"gate failed: {name}")


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def pipeline_path(variant, fit):
    if fit == "final":
        return RUN16 / "pipelines" / VARIANT_DIR[variant] / "RF_Standard.joblib"
    return FOLDP / "pipelines" / fit / VARIANT_DIR[variant] / "RF_Standard.joblib"


def transformer_path(name, fit):
    if fit == "final":
        return RUN16 / "transformers" / f"{name}.joblib"
    return RUN16 / "folds" / fit / "transformers" / f"{name}.joblib"


# ── Data ──────────────────────────────────────────────────────────────────────────────────────────────────────────
def load_rows():
    split = json.loads(SPLIT.read_text(encoding="utf-8"))
    rows = pd.DataFrame(split["rows"]).sort_values("row_id").reset_index(drop=True)
    tab = pd.read_csv(TABLE, float_precision="round_trip", low_memory=False)
    band_cols = []
    for c in tab.columns:
        try:
            float(c)
            band_cols.append(c)
        except ValueError:
            pass
    src_wl = np.array([float(c) for c in band_cols])
    tab = tab.set_index("row_id").loc[rows.row_id.values]
    gate("table rows for the split are status == ok", bool((tab.status == "ok").all()), f"{len(tab)} rows")
    gate("table class_id == split class_id", bool((tab.class_id.values == rows.class_id.values).all()))
    X, status, _ = PP.preprocess_spectra(tab[band_cols].values, src_wl)
    gate("preprocess_spectra: every split row is ok", bool((status == PP.STATUS_OK).all()))
    wl = PP.load_canonical_wavelengths()
    gate("369 canonical bands", X.shape[1] == 369 == len(wl), str(X.shape))
    rows["TARGET_FID_tab"] = tab.TARGET_FID.values
    return rows, X, wl


def wavelength_groups(wl):
    """Contiguous 25 nm groups inside each kept segment (never across a removed window).
    Bins start at the first band of each segment. A trailing bin with fewer than 3 bands is merged into the
    previous bin of the same segment."""
    seg = np.zeros(len(wl), dtype=int)
    for lo, hi in PP.DROP_WINDOWS_NM[1:]:
        seg += (wl >= hi).astype(int)
    gid = np.empty(len(wl), dtype=int)
    g0 = 0
    for s in np.unique(seg):
        m = np.where(seg == s)[0]
        start = wl[m[0]]
        local = np.floor((wl[m] - start) / GROUP_NM + 1e-9).astype(int)
        last = local.max()
        if last > 0 and (local == last).sum() < 3:
            local[local == last] = last - 1
        gid[m] = g0 + local
        g0 += local.max() + 1
    return gid


# ── Permutation importance ────────────────────────────────────────────────────────────────────────────────────────
def perm_drop(predict, Z, y, col_sets, perms):
    base = balanced_accuracy_score(y, predict(Z))
    out = np.empty((len(col_sets), len(perms)))
    for i, cols in enumerate(col_sets):
        Zp = Z.copy()
        for r, p in enumerate(perms):
            Zp[:, cols] = Z[p][:, cols]
            out[i, r] = base - balanced_accuracy_score(y, predict(Zp))
        # restore not needed: Zp rebuilt per column set
    return base, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    fits = ["cv1"] if args.smoke else FITS
    n_rep = 2 if args.smoke else N_REPEATS
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = OUT_ROOT / (f"importance_v01_smoke_{ts}" if args.smoke else f"importance_v01_{ts}")
    out.mkdir(parents=True, exist_ok=False)
    t_start = time.time()
    log(f"out: {out}; fits {fits}; repeats {n_rep}")

    rows, X, wl = load_rows()
    y_all = rows.class_id.values.astype(int)
    fold_of_fit = {f"cv{k}": k for k in range(1, 5)} | {"final": 0}
    gid = wavelength_groups(wl)
    groups = [np.where(gid == g)[0] for g in np.unique(gid)]
    grp_df = pd.DataFrame({"group": np.unique(gid),
                           "wl_start_nm": [wl[g].min() for g in groups], "wl_end_nm": [wl[g].max() for g in groups],
                           "n_bands": [len(g) for g in groups]})
    gate("groups never cross a removed window",
         all(not ((wl[g].min() < hi) and (wl[g].max() > lo)) for g in groups for lo, hi in PP.DROP_WINDOWS_NM[1:]),
         f"{len(groups)} groups, {grp_df.n_bands.min()}-{grp_df.n_bands.max()} bands each")

    pred16 = pd.read_csv(RUN16 / "predictions.csv.gz", float_precision="round_trip")
    res16 = json.loads((RUN16 / "results.json").read_text(encoding="utf-8"))
    cvm = pd.read_csv(RUN16 / "cv_fold_metrics.csv")

    gini_raw, pi_band, pi_group, fe_gini, fe_pi, fe_src, base_rec = [], [], [], [], [], [], []
    fe_names = None
    for fi, fit in enumerate(fits):
        k = fold_of_fit[fit]
        idx = np.where(rows.fold.values == k)[0]
        Xe, ye = X[idx], y_all[idx]
        rng = np.random.default_rng([SEED, fi if not args.smoke else 0])
        perms = [rng.permutation(len(idx)) for _ in range(n_rep)]
        for v in ["Raw", "FE"]:
            pipe = joblib.load(pipeline_path(v, fit))
            # gate: the Pipeline reproduces control_16's OOF probabilities for these rows, bit for bit
            ref = pred16[(pred16.representation == REP_LABEL[v]) & (pred16.rf_config == "RF Standard") &
                         (pred16.fit == fit)].set_index("row_id").loc[rows.row_id.values[idx]]
            prob = pipe.predict_proba(Xe)
            gate(f"{v} {fit}: Pipeline probabilities == control_16 predictions ({len(idx)} rows)",
                 np.array_equal(prob, ref[PC].values))
            rf = pipe.named_steps["rf"]
            if v == "Raw":
                gini_raw.append(pd.DataFrame({"fit": fit, "band": np.arange(369), "wavelength_nm": wl,
                                              "gini": rf.feature_importances_}))
                t0 = time.time()
                base, d1 = perm_drop(pipe.predict, Xe, ye, [[j] for j in range(369)], perms)
                _, d2 = perm_drop(pipe.predict, Xe, ye, groups, perms)
                log(f"  Raw {fit}: base row BA {base:.6f}; permutation {time.time() - t0:.0f}s")
                ref_ba = (res16[RAW_LABEL]["RF Standard"]["test_score"]["balanced_accuracy"] if fit == "final" else
                          float(cvm[(cvm.Dataset == RAW_LABEL) & (cvm.Model == "RF Standard") &
                                    (cvm.fold.astype(str) == str(k))].balanced_accuracy.iloc[0]))
                gate(f"Raw {fit}: baseline row BA == run record", abs(base - ref_ba) < 1e-6, f"{base:.6f} vs {ref_ba:.6f}")
                base_rec.append({"model": "Raw", "fit": fit, "eval_fold": k, "n_rows": len(idx), "row_BA": base})
                for r in range(n_rep):
                    pi_band.append(pd.DataFrame({"fit": fit, "repeat": r, "band": np.arange(369),
                                                 "wavelength_nm": wl, "ba_drop": d1[:, r]}))
                    pi_group.append(pd.DataFrame({"fit": fit, "repeat": r, "group": grp_df.group,
                                                  "ba_drop": d2[:, r]}))
            else:
                feat = pipe.named_steps["features"]
                names = list(feat.get_feature_names_out())
                fe_names = fe_names or names
                assert names == fe_names
                Z = feat.transform(Xe)
                gate(f"FE {fit}: select step is passthrough, 44 features",
                     pipe.named_steps["select"] == "passthrough" and Z.shape[1] == 44)
                fe_gini.append(pd.DataFrame({"fit": fit, "feature": names, "gini": rf.feature_importances_}))
                src = np.array([n.split("_")[0] for n in names])
                sources = ["PCA", "LDA", "ICA", "MNF"]
                base, d1 = perm_drop(rf.predict, Z, ye, [[j] for j in range(44)], perms)
                _, d2 = perm_drop(rf.predict, Z, ye, [np.where(src == s)[0] for s in sources], perms)
                base_rec.append({"model": "AB FE all", "fit": fit, "eval_fold": k, "n_rows": len(idx), "row_BA": base})
                for r in range(n_rep):
                    fe_pi.append(pd.DataFrame({"fit": fit, "repeat": r, "feature": names, "ba_drop": d1[:, r]}))
                    fe_src.append(pd.DataFrame({"fit": fit, "repeat": r, "source": sources, "ba_drop": d2[:, r]}))

    gini_raw = pd.concat(gini_raw)
    if "final" in fits:
        ref = pd.read_csv(RUN16 / "importance_by_wavelength.csv", float_precision="round_trip")
        g_final = gini_raw[gini_raw.fit == "final"].gini.values
        gate("final-fit Gini == control_16 importance_by_wavelength.csv",
             np.array_equal(g_final, ref.raw_rf_importance_final.values),
             f"max |diff| {np.abs(g_final - ref.raw_rf_importance_final.values).max():.3g}")
    pi_band, pi_group = pd.concat(pi_band), pd.concat(pi_group)
    fe_gini, fe_pi, fe_src = pd.concat(fe_gini), pd.concat(fe_pi), pd.concat(fe_src)

    # ── summaries (mean over repeats per fit, then mean ± SD over fits) ──
    def across_fits(df, keys, val):
        per_fit = df.groupby(["fit"] + keys, sort=False)[val].mean().reset_index()
        s = per_fit.groupby(keys, sort=False)[val].agg(["mean", "std", "count"]).reset_index()
        fin = per_fit[per_fit.fit == fits[-1]].set_index(keys)[val].rename(f"{fits[-1]}")
        return per_fit, s.merge(fin.reset_index(), on=keys, how="left")

    _, s_gini = across_fits(gini_raw, ["band", "wavelength_nm"], "gini")
    pf_band, s_band = across_fits(pi_band, ["band", "wavelength_nm"], "ba_drop")
    pf_group, s_group = across_fits(pi_group, ["group"], "ba_drop")
    s_group = grp_df.merge(s_group, on="group")
    s_group["rank"] = s_group["mean"].rank(ascending=False, method="first").astype(int)

    # ── FE all: ICA matching across fits (scores on all ok rows), then per-feature summaries ──
    fe_t = {f: joblib.load(transformer_path("AB_FE_all", f)) for f in fits}
    ref_fit = fits[-1]
    ica_ref = dict(fe_t[ref_fit].parts)["ICA"]
    S_ref = ica_ref.transform(X)
    ica_map, match_rows = {}, []
    for f in fits:
        S = dict(fe_t[f].parts)["ICA"].transform(X)
        C = np.abs(np.corrcoef(S_ref.T, S.T)[:30, 30:])
        r_i, c_i = linear_sum_assignment(-C)
        ica_map[f] = dict(zip(c_i, r_i))           # fit component -> reference component
        for a, b in zip(r_i, c_i):
            match_rows.append({"fit": f, "ref_component": f"ICA_{a + 1}", "fit_component": f"ICA_{b + 1}",
                               "abs_r": C[a, b]})
    match_df = pd.DataFrame(match_rows)
    log(f"ICA matching |r| to {ref_fit}: median {match_df.abs_r.median():.3f}, min {match_df.abs_r.min():.3f}")

    def ref_name(f, n):
        if n.startswith("ICA_"):
            return f"ICA_{ica_map[f][int(n.split('_')[1]) - 1] + 1}"
        return n

    for df in (fe_gini, fe_pi):
        df["feature_ref"] = [ref_name(f, n) for f, n in zip(df.fit, df.feature)]
    _, s_fe_gini = across_fits(fe_gini, ["feature_ref"], "gini")
    _, s_fe_pi = across_fits(fe_pi, ["feature_ref"], "ba_drop")
    _, s_fe_src = across_fits(fe_src, ["source"], "ba_drop")
    s_fe = s_fe_gini.rename(columns={"mean": "gini_mean", "std": "gini_sd", "count": "n_fits",
                                     ref_fit: f"gini_{ref_fit}"}).merge(
        s_fe_pi.rename(columns={"mean": "pi_mean", "std": "pi_sd", "count": "n_fits_pi",
                                ref_fit: f"pi_{ref_fit}"}), on="feature_ref")
    s_fe["source"] = s_fe.feature_ref.str.split("_").str[0]
    ica_rank = s_fe[s_fe.source == "ICA"].sort_values("gini_mean", ascending=False)
    top_ica = list(ica_rank.feature_ref.iloc[:4])
    log(f"top-4 ICA (mean Gini, matched): {top_ica}")

    # ── Structure correlations + coefficients (A2) ──
    Xc = X - X.mean(axis=0)
    Xs = Xc / np.linalg.norm(Xc, axis=0)

    def struct_corr(scores):
        Sc = scores - scores.mean(axis=0)
        return (Xs.T @ (Sc / np.linalg.norm(Sc, axis=0)))      # (369, n_comp)

    def coefs(t, kind):
        if kind == "LDA":
            return t.scalings_[:, :t.n_components].T
        return t.components_                                      # PCA / MNF / ICA (unmixing rows)

    sc_rows, co_rows = [], []
    for kind in ["LDA", "MNF", "PCA"]:
        ref_scores = joblib.load(transformer_path(kind, ref_fit)).transform(X)
        for f in fits:
            t = joblib.load(transformer_path(kind, f))
            S = t.transform(X)
            ncomp = S.shape[1]
            sign = np.sign([np.corrcoef(S[:, c], ref_scores[:, c])[0, 1] for c in range(ncomp)])
            R = struct_corr(S) * sign
            B = coefs(t, kind) * sign[:, None]
            for c in range(ncomp):
                sc_rows.append(pd.DataFrame({"kind": kind, "fit": f, "component": f"{kind}_{c + 1}",
                                             "wavelength_nm": wl, "r": R[:, c]}))
                co_rows.append(pd.DataFrame({"kind": kind, "fit": f, "component": f"{kind}_{c + 1}",
                                             "wavelength_nm": wl, "coef": B[c]}))
            if f == ref_fit:
                part = dict(fe_t[ref_fit].parts)[kind]
                d = np.abs(part.transform(X) - S).max()
                gate(f"{kind}: standalone {ref_fit} transformer == AB FE all part (same input)", d == 0.0,
                     f"max |diff| {d:.3g}")
    for name in top_ica:
        c = int(name.split("_")[1]) - 1
        R = struct_corr(S_ref)[:, c]
        sgn = np.sign(R[np.argmax(np.abs(R))])                    # ICA sign is arbitrary: largest |r| positive
        sc_rows.append(pd.DataFrame({"kind": "ICA", "fit": ref_fit, "component": name, "wavelength_nm": wl,
                                     "r": R * sgn}))
        co_rows.append(pd.DataFrame({"kind": "ICA", "fit": ref_fit, "component": name, "wavelength_nm": wl,
                                     "coef": ica_ref.components_[c] * sgn}))
    sc_df, co_df = pd.concat(sc_rows), pd.concat(co_rows)

    # ── Class mean spectra (A4) ──
    cls = []
    for c in range(K):
        m = y_all == c
        cls.append(pd.DataFrame({"class_id": c, "wavelength_nm": wl, "mean": X[m].mean(axis=0),
                                 "sd": X[m].std(axis=0, ddof=1), "n_rows": int(m.sum()),
                                 "n_points": int(rows.TARGET_FID[m].nunique())}))
    cls = pd.concat(cls)

    # ── write ──
    files = {
        "gini_raw_per_fit.csv": gini_raw, "gini_raw_summary.csv": s_gini,
        "perm_band_per_repeat.csv": pi_band, "perm_band_summary.csv": s_band,
        "perm_group_per_repeat.csv": pi_group, "perm_group_summary.csv": s_group, "groups_25nm.csv": grp_df,
        "fe_gini_per_fit.csv": fe_gini, "fe_perm_per_repeat.csv": fe_pi, "fe_feature_summary.csv": s_fe,
        "fe_source_per_repeat.csv": fe_src, "fe_source_summary.csv": s_fe_src, "ica_matching.csv": match_df,
        "structure_correlations.csv": sc_df, "coefficients.csv": co_df, "class_mean_spectra.csv": cls,
        "baseline_ba.csv": pd.DataFrame(base_rec),
    }
    for n, df in files.items():
        df.to_csv(out / n, index=False)
    try:
        commit = subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip()
        dirty = subprocess.check_output(["git", "-C", str(REPO), "status", "--porcelain"], text=True).strip()
    except Exception:
        commit, dirty = "unknown", "unknown"
    meta = {
        "script": str(Path(__file__).relative_to(REPO)), "script_md5": md5(Path(__file__)),
        "started": datetime.fromtimestamp(t_start).isoformat(), "minutes": round((time.time() - t_start) / 60, 2),
        "smoke": args.smoke, "SEED": SEED, "n_repeats": n_rep, "fits": fits, "group_nm": GROUP_NM,
        "n_groups": len(groups), "metric": "row-level balanced accuracy drop on the fit's own OOF rows",
        "permutations": "one row permutation per repeat per fit, shared by all bands / groups / features of that fit",
        "structure_correlation_rows": "all 5,911 ok rows (pooled), final or per-fold transformer applied",
        "sign_alignment": "LDA/MNF/PCA: sign of corr(score_fit, score_final) per component; ICA: largest |r| positive",
        "ica_matching": "Hungarian on |corr| of ICA scores (all ok rows), each fit vs final; for FE all importance",
        "top4_ica": top_ica, "gates": GATES, "git_commit": commit, "git_dirty": bool(dirty),
        "inputs": {"split": str(SPLIT), "split_md5": md5(SPLIT), "table": str(TABLE), "table_md5": md5(TABLE),
                   "predictions_md5": md5(RUN16 / "predictions.csv.gz"), "run16": str(RUN16), "fold_pipelines": str(FOLDP),
                   "pipelines_md5": {f"{v}/{f}": md5(pipeline_path(v, f)) for v in VARIANT_DIR for f in fits}},
    }
    (out / "run_metadata.json").write_text(json.dumps(meta, indent=1, default=str), encoding="utf-8")
    (out / "run_log.txt").write_text("\n".join(LOG), encoding="utf-8")
    log(f"done in {(time.time() - t_start) / 60:.1f} min -> {out}")


if __name__ == "__main__":
    main()
