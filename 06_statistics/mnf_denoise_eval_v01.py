"""Phase 3, Task 2: MNF denoising before Raw classification, evaluated on the training table (no cube I/O).

Run in BioScape_SK_202511:
    python mnf_denoise_eval_v01.py
Basis: native evaluation rows are bit-identical to the table rows (parity gate + consistency check v02, 45/45), so
X_np of the control_16 notebook (its own cells, executed unchanged, as regen_fold_pipelines_v01) is the native input.

Per fit (cv1-cv4, final; control_16 FIT_PLAN):
  bal  = tr_rows[undersample_rows(y[tr_rows], SEED)]            (the fit's balanced training rows, as RF Standard)
  den  = MNFDenoiser(pooled noise mnf_noise_v01.npz).fit(X[bal])   (all 369 components; common/mnf_denoise_v01.py)
  for k in K: X_k = den.transform(X, k)
    (A) the existing Raw Pipeline of the fit (final: control_16 pipelines/; cv: _fold_pipelines_v01/) on X_k[ev]
    (B) MAIN: RF refitted on X_k[bal] (build_representation(Raw spec) + RandomForestClassifier(n_jobs=-1,
        random_state=SEED), as the run), evaluated on X_k[ev]
Controls (reported, not gating unless marked):
  - baseline: (A) pipeline on the un-denoised rows == predictions.csv.gz probabilities (GATE, bit-identical);
    (B) refit on the un-denoised rows: fingerprint == fit_records.json (GATE)
  - MNF of the denoiser: components_[:5] == the run's saved MNF transformer of the same fit (np.array_equal)
  - inverse identity |C N C^T - I| and k = 369 reconstruction error (should be ~1e-12 relative)
  - k = 369 (full reconstruction) for (A) and (B): agreement with the baseline (rounding only)
Metrics: OA, BA, macro-F1 per row and per point (score_predictions / score_points of the notebook);
CV mean +- SD (ddof=1, cv1-4) and holdout (final). Descriptive only; no k is selected.
Outputs: <outputs_dir>/mnf_denoise_v01_<stamp>/ (metrics, eigenvalues, controls,
predictions, metadata); figure + summary tables into this folder.
"""
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "04_training"))
import regen_fold_pipelines_v01 as rg            # noqa: E402  (notebook loader; main() not run)

REPO = rg.REPO
sys.path.insert(0, str(REPO))
from common import mnf_denoise_v01 as mdn         # noqa: E402
from common import config as C  # noqa: E402

RUN_DIR = rg.RUN_DIR
FOLD_DIR = rg.OUT_DIR
POINTS_RUN = C.path("outputs_dir") / C.run("points_full")
OUT_BASE = C.path("outputs_dir")
K_LIST = [5, 10, 20, 40, 108]
K_FULL = 369
RAW = "Raw (~5.0nm)"
METRICS = {"OA": "accuracy", "BA": "balanced_accuracy", "macro_F1": "f1_macro"}


def main():
    t0 = time.time()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = OUT_BASE / f"mnf_denoise_v01_{stamp}"
    out.mkdir(parents=True)
    os.chdir(REPO)
    run_meta = json.loads((RUN_DIR / "run_metadata.json").read_text(encoding="utf-8"))
    ns = rg.load_notebook_namespace()
    assert ns["SPLIT_MD5"] == run_meta["split_md5"] and ns["TABLE_MD5"] == run_meta["table_md5"]
    assert not ns["SMOKE_TEST"]
    X_np, y_all, meta = ns["X_np"], ns["y_all"], ns["meta"]
    CLASS_IDS, RS = ns["CLASS_IDS"], ns["RANDOM_STATE"]
    noise = ns["MNF_NOISE_COV"]
    assert X_np.shape[1] == 369 and noise.shape == (369, 369)
    spec = {s["label"]: s for s in ns["DATASET_SPECS"]}[RAW]
    assert spec.get("ds") is None and spec.get("dr") is None and spec.get("srf") is None and spec.get("build") is None
    from sklearn.ensemble import RandomForestClassifier
    fit_records = json.loads((RUN_DIR / "fit_records.json").read_text(encoding="utf-8"))
    preds = pd.read_csv(RUN_DIR / "predictions.csv.gz")
    preds = preds[(preds.rf_config == "RF Standard") & (preds.representation == RAW)]
    PC = [f"prob_{c}" for c in CLASS_IDS]

    def score(ev_rows, prob, pred):
        y_ev = y_all[ev_rows]
        r = ns["score_predictions"](y_ev, pred, prob)
        p = ns["score_points"](meta.TARGET_FID.values[ev_rows], y_ev, prob)
        return {**{f"row_{k}": r[v] for k, v in METRICS.items()}, **{f"point_{k}": p[v] for k, v in METRICS.items()},
                "n_rows": len(ev_rows), "n_points": int(p["n"])}

    def rf_prob(model, X):
        pr = np.zeros((len(X), len(CLASS_IDS)))
        pr[:, np.searchsorted(CLASS_IDS, model.classes_)] = model.predict_proba(X)
        return pr

    res, ctrl, eig, pred_rows = [], [], [], []
    for fit_name, tr_mask, ev_mask, ev_set in ns["FIT_PLAN"]:
        tf = time.time()
        tr_rows = np.flatnonzero(tr_mask)
        bal = tr_rows[ns["undersample_rows"](y_all[tr_rows], RS)]
        ev_rows = np.flatnonzero(ev_mask)
        y_tr = y_all[bal]
        c = {"fit": fit_name, "n_train_balanced": len(bal), "n_eval": len(ev_rows)}
        # (A) model: the existing Raw Pipeline of this fit
        ppath = (RUN_DIR / "pipelines" / "Raw_5.0nm" / "RF_Standard.joblib" if fit_name == "final"
                 else FOLD_DIR / "pipelines" / fit_name / "Raw_5.0nm" / "RF_Standard.joblib")
        pipe = joblib.load(ppath)
        c["pipeline"] = C.rel(ppath)
        c["pipeline_md5"] = rg.md5(ppath)
        ref = preds[preds.fit == fit_name]
        assert np.array_equal(ref.row_id.values, meta.row_id.values[ev_rows]), fit_name
        pA0 = pipe.predict_proba(X_np[ev_rows])
        c["GATE_A_baseline_prob_bit_identical"] = bool(np.array_equal(pA0, ref[PC].values))
        # (B) baseline refit on un-denoised rows
        X_tr0, X_ev0, tr0, _ = ns["build_representation"](spec, X_np[bal], y_tr, X_np[ev_rows], RS)
        assert tr0 is None
        rf0 = RandomForestClassifier(n_jobs=-1, random_state=RS).fit(X_tr0, y_tr)
        c["GATE_B_baseline_fingerprint_equal"] = ns["rf_fingerprint"](rf0) == fit_records[RAW][fit_name]["fingerprints"]["RF Standard"]
        pB0 = rf_prob(rf0, X_ev0)
        c["B_baseline_prob_equal_A_baseline"] = bool(np.array_equal(pB0, pA0))
        if not (c["GATE_A_baseline_prob_bit_identical"] and c["GATE_B_baseline_fingerprint_equal"]):
            ctrl.append(c)
            pd.DataFrame(ctrl).to_csv(out / "controls.csv", index=False)
            raise SystemExit(f"GATE FAILED for {fit_name}: {c}")
        base = score(ev_rows, pA0, pipe.predict(X_np[ev_rows]))
        res.append({"fit": fit_name, "variant": "baseline (no denoising)", "k": 0, **base})
        # denoiser fitted on this fit's balanced training rows
        den = mdn.MNFDenoiser(noise).fit(X_np[bal])
        saved = joblib.load(RUN_DIR / ("transformers" if fit_name == "final" else Path("folds") / fit_name / "transformers")
                            / "MNF.joblib")
        c["mnf_first5_equal_saved_MNF_transformer"] = bool(np.array_equal(den.mnf_.components_[:5], saved.components_))
        c["inverse_check_max_abs"] = den.inverse_check_max_abs
        c["n_lambda_gt_1"] = den.n_snr_positive()
        Xf = den.transform(X_np[ev_rows], K_FULL)
        c["k369_recon_max_rel_err"] = float(np.abs(Xf - X_np[ev_rows]).max() / np.abs(X_np[ev_rows]).max())
        lam = den.eigenvalues_
        eig.append({"fit": fit_name, **{f"lambda_{i + 1}": float(v) for i, v in enumerate(lam)}})
        for k in K_LIST + [K_FULL]:
            Xk_tr, Xk_ev = den.transform(X_np[bal], k), den.transform(X_np[ev_rows], k)
            pA = pipe.predict_proba(Xk_ev)
            predA = pipe.predict(Xk_ev)
            Xb_tr, Xb_ev, trb, _ = ns["build_representation"](spec, Xk_tr, y_tr, Xk_ev, RS)
            rf = RandomForestClassifier(n_jobs=-1, random_state=RS).fit(Xb_tr, y_tr)
            pB = rf_prob(rf, Xb_ev)
            predB = rf.predict(Xb_ev)
            for v, pr, pd_ in (("A: existing Raw Pipeline", pA, predA), ("B: Raw RF refitted on denoised", pB, predB)):
                res.append({"fit": fit_name, "variant": v, "k": k, **score(ev_rows, pr, pd_)})
                if k != K_FULL:
                    d = pd.DataFrame(pr, columns=PC)
                    d.insert(0, "predicted", pd_)
                    d.insert(0, "true", y_all[ev_rows])
                    d.insert(0, "k", k)
                    d.insert(0, "variant", v[0])
                    d.insert(0, "fit", fit_name)
                    d.insert(0, "TARGET_FID", meta.TARGET_FID.values[ev_rows])
                    d.insert(0, "row_id", meta.row_id.values[ev_rows])
                    pred_rows.append(d)
            if k == K_FULL:
                c["k369_A_pred_agree_baseline"] = float((predA == pipe.predict(X_np[ev_rows])).mean())
                c["k369_B_pred_agree_baseline"] = float((predB == rf0.predict(X_ev0)).mean())
            # sanity: denoised training rows for (B) are the only RF input change
            assert trb is None
        c["seconds"] = round(time.time() - tf, 1)
        ctrl.append(c)
        print(f"{fit_name}: gates A {c['GATE_A_baseline_prob_bit_identical']} B {c['GATE_B_baseline_fingerprint_equal']} | "
              f"MNF[:5]==saved {c['mnf_first5_equal_saved_MNF_transformer']} | n(lambda>1) {c['n_lambda_gt_1']} | "
              f"inv {c['inverse_check_max_abs']:.1e} recon {c['k369_recon_max_rel_err']:.1e} | k369 agree "
              f"A {c['k369_A_pred_agree_baseline']:.4f} B {c['k369_B_pred_agree_baseline']:.4f} | {c['seconds']} s",
              flush=True)

    R = pd.DataFrame(res)
    R.to_csv(out / "metrics_per_fit.csv", index=False)
    pd.DataFrame(ctrl).to_csv(out / "controls.csv", index=False)
    pd.DataFrame(eig).to_csv(out / "mnf_eigenvalues_per_fit.csv", index=False)
    pd.concat(pred_rows, ignore_index=True).to_csv(out / "predictions_rows.csv.gz", index=False)
    # CV mean +- SD (ddof=1) and holdout
    S = []
    for (v, k), g in R.groupby(["variant", "k"], sort=False):
        cv, ho = g[g.fit != "final"], g[g.fit == "final"].iloc[0]
        rec = {"variant": v, "k": k}
        for lev in ("row", "point"):
            for m in METRICS:
                col = f"{lev}_{m}"
                rec[f"{col}_cv_mean"] = float(cv[col].mean())
                rec[f"{col}_cv_sd"] = float(cv[col].std(ddof=1))
                rec[f"{col}_holdout"] = float(ho[col])
        S.append(rec)
    S = pd.DataFrame(S)
    S.to_csv(out / "metrics_summary.csv", index=False)
    # reference: Raw at native and at 10 m from the points-mode run (all rows)
    ref = pd.read_csv(POINTS_RUN / "accuracy_cv_vs_holdout.csv", float_precision="round_trip")
    ref = ref[(ref.representation == RAW) & (ref.subset == "all") & ref.resolution.isin(["native", "10m"])]
    ref.to_csv(out / "reference_raw_native_10m.csv", index=False)
    # baseline (k=0) must equal points-mode Raw native (same rows, same model) -- consistency
    b = S[S.k == 0].iloc[0]
    chk = {}
    for lev in ("row", "point"):
        rn = ref[(ref.resolution == "native") & (ref.level == lev)].iloc[0]
        for m in METRICS:
            chk[f"{lev}_{m}"] = bool(b[f"{lev}_{m}_cv_mean"] == rn[f"{m}_cv_mean"] and b[f"{lev}_{m}_holdout"] == rn[f"{m}_holdout"])
    figure(S, ref, C.path("work_dir") / "mnf_denoise_eval_v01_curves.png")
    tables(S, ref, ctrl, C.path("work_dir") / "mnf_denoise_eval_v01_tables.md")
    import sklearn
    meta_out = {"created": datetime.now().isoformat(timespec="seconds"), "script": "Pipeline_continuity_tests/Phase3/mnf_denoise_eval_v01.py",
                "script_md5": rg.md5(__file__), "denoise_module": "common/mnf_denoise_v01.py", "denoise_md5": rg.md5(mdn.__file__),
                "mnf_md5": rg.md5(REPO / "common" / "mnf.py"), "noise_file": "common/mnf_noise_v01.npz",
                "noise_md5": rg.md5(REPO / "common" / "mnf_noise_v01.npz"), "source_run": RUN_DIR.name,
                "fold_pipelines": FOLD_DIR.name, "points_run_reference": POINTS_RUN.name, "k": K_LIST, "k_control": K_FULL,
                "SEED": int(RS), "split_md5": ns["SPLIT_MD5"], "table_md5": ns["TABLE_MD5"],
                "baseline_equals_points_mode_raw_native": chk,
                "versions": {"python": sys.version.split()[0], "numpy": np.__version__, "sklearn": sklearn.__version__},
                "minutes": round((time.time() - t0) / 60, 2)}
    (out / "run_metadata.json").write_text(json.dumps(meta_out, indent=1))
    print(f"\nbaseline == points-mode Raw native: {chk}")
    print(S[["variant", "k", "row_BA_cv_mean", "row_BA_cv_sd", "row_BA_holdout", "point_BA_cv_mean", "point_BA_holdout"]].to_string())
    print(f"\noutput {out}; {meta_out['minutes']} min")


def figure(S, ref, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5), sharex=True)
    ks = K_LIST
    style = {"A": ("#7a7a7a", "s", "A: existing Raw Pipeline"), "B": ("#1f5fa8", "o", "B: Raw RF refitted (main)")}
    for i, lev in enumerate(("row", "point")):
        for j, m in enumerate(METRICS):
            ax = axes[i, j]
            col = f"{lev}_{m}"
            for v in ("A", "B"):
                g = S[S.variant.str.startswith(v) & S.k.isin(ks)].sort_values("k")
                colr, mk, lab = style[v]
                ax.errorbar(g.k, g[f"{col}_cv_mean"], yerr=g[f"{col}_cv_sd"], color=colr, marker=mk, ms=5, lw=1.5,
                            capsize=3, label=f"{lab}, CV mean ± SD")
                ax.plot(g.k, g[f"{col}_holdout"], color=colr, marker=mk, ms=6, lw=1, ls="--", mfc="white",
                        label=f"{lab}, holdout")
            for res, ls in (("native", "-"), ("10m", ":")):
                r = ref[(ref.resolution == res) & (ref.level == lev)].iloc[0]
                ax.axhline(r[f"{m}_cv_mean"], color="#c0392b", ls=ls, lw=1.2, label=f"Raw {res}, CV mean")
                ax.axhline(r[f"{m}_holdout"], color="#e59866", ls=ls, lw=1.2, label=f"Raw {res}, holdout")
            ax.set_xscale("log")
            ax.set_xticks(ks)
            ax.set_xticklabels([str(k) for k in ks])
            ax.set_title(f"{m}, {lev} level", fontsize=10)
            ax.grid(alpha=0.3)
            if i == 1:
                ax.set_xlabel("MNF components kept (k)")
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=4, fontsize=8, frameon=False)
    fig.suptitle("MNF denoising before Raw RF (native resolution, training-table rows)", fontsize=11)
    fig.tight_layout(rect=(0, 0.09, 1, 0.97))
    fig.savefig(path, dpi=150)


def tables(S, ref, ctrl, path):
    L = []
    for lev in ("row", "point"):
        for m in METRICS:
            col = f"{lev}_{m}"
            L.append(f"#### {m}, {lev} level: CV mean ± SD (cv1–4) / holdout\n")
            L.append("| Variant | " + " | ".join(f"k = {k}" for k in K_LIST) + " | k = 369 (control) |")
            L.append("|---|" + "---|" * (len(K_LIST) + 1))
            for v in ("A", "B"):
                g = S[S.variant.str.startswith(v)].set_index("k")
                name = g.variant.iloc[0]
                L.append(f"| {name} | " + " | ".join(f"{g.loc[k, f'{col}_cv_mean']:.3f} ± {g.loc[k, f'{col}_cv_sd']:.3f} / "
                                                   f"{g.loc[k, f'{col}_holdout']:.3f}" for k in K_LIST + [K_FULL]) + " |")
            b = S[S.k == 0].iloc[0]
            L.append(f"| Raw, no denoising (native) | {b[f'{col}_cv_mean']:.3f} ± {b[f'{col}_cv_sd']:.3f} / "
                     f"{b[f'{col}_holdout']:.3f} |" + " |" * len(K_LIST))
            r = ref[(ref.resolution == "10m") & (ref.level == lev)].iloc[0]
            L.append(f"| Raw at 10 m (points mode, all rows) | {r[f'{m}_cv_mean']:.3f} ± {r[f'{m}_cv_sd']:.3f} / "
                     f"{r[f'{m}_holdout']:.3f} |" + " |" * len(K_LIST))
            L.append("")
    C = pd.DataFrame(ctrl)
    L.append("#### Controls per fit\n")
    cols = ["fit", "n_train_balanced", "n_eval", "GATE_A_baseline_prob_bit_identical", "GATE_B_baseline_fingerprint_equal",
            "mnf_first5_equal_saved_MNF_transformer", "n_lambda_gt_1", "inverse_check_max_abs", "k369_recon_max_rel_err",
            "k369_A_pred_agree_baseline", "k369_B_pred_agree_baseline", "seconds"]
    L.append("| " + " | ".join(cols) + " |")
    L.append("|" + "---|" * len(cols))
    for _, r in C[cols].iterrows():
        L.append("| " + " | ".join(f"{v:.1e}" if isinstance(v, float) and abs(v) < 1e-3 else
                                   (f"{v:.4f}" if isinstance(v, float) else str(v)) for v in r.values) + " |")
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
