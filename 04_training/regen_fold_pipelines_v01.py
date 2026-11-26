"""Phase 3 (f2, option ii): regenerate the per-fold (cv1-cv4) Pipelines of the canonical control_16 run.

Run in BioScape_SK_202511, from anywhere:
    python regen_fold_pipelines_v01.py > <scratchpad>/regen_fold_pipelines_v01_output.txt

Nothing of control_16 is edited. The notebook's own code is used: the code cells listed in NB_CELLS are read from
Phase_01/Modelling/control_16_20261118_v01.ipynb and executed unchanged (MAKE_PLOTS off), which gives the same
table rows, split, X_np, y_all, FIT_PLAN, DATASET_SPECS, undersample_rows, build_representation, rf_fingerprint,
SIM_OPS and constants as the run. The RF Standard part of train_and_evaluate's fit loop is repeated per fit:
    bal = tr_rows[undersample_rows(y_all[tr_rows], RANDOM_STATE)]
    X_tr, X_ev, transformer, _ = build_representation(spec, X_np[bal], y_all[bal], X_np[ev_rows], RANDOM_STATE)
    rf = RandomForestClassifier(n_jobs=-1, random_state=RANDOM_STATE).fit(X_tr, y_tr)
(RF Standard's RF does not depend on the Top-N / Boruta calls of the ablation specs: its random_state is an int.)

Checks per (variant, fit) -- a fit is saved only if ALL pass; failures are reported, not hidden:
  1. rf_fingerprint == run fit_records.json[variant][fit]['fingerprints']['RF Standard']
  2. predict_proba / predict on the fit's evaluation rows == predictions.csv.gz (same row_id order), np.array_equal
  3. the refitted transformer's output on the evaluation rows == the saved folds/<fit>/transformers/<variant>.joblib
     output (np.array_equal); not applicable to Raw and the SIM sensor variants (no fitted transformer)
  4. the assembled one-.predict() Pipeline (fp.make_pipeline / ss.make_pipeline, as the run's final fit) gives the
     same probabilities and predictions, before and after a joblib round trip
The final fit is regenerated too, as a control only (checks 1, 2, 4 against the run; not saved).

Output (new folder next to the run; the run folder is not touched):
  Phase_01/Modelling/Scoring/control_16_20261118_v01_full_20261118_233920_fold_pipelines_v01/
      pipelines/<fit>/<variant>/RF_Standard.joblib   (git-ignored by 'Scoring/*/pipelines/')
      fold_pipelines_manifest.csv                    (md5 per file + check results; committed)
      fold_pipelines_metadata.json
"""
import hashlib
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from common import config as C  # noqa: E402
RUN_DIR = C.path("scoring_dir") / C.run("control16")
NOTEBOOK = REPO / "04_training" / "control_16_20261118_v01.ipynb"
OUT_DIR = C.path("scoring_dir") / C.run("fold_pipelines")
NB_CELLS = [2, 4, 6, 7, 8, 10, 11, 15, 26]     # imports, config, helpers, functions, split/table, specs
VARIANTS = ["Raw (~5.0nm)", "PCA", "LDA", "ICA", "MNF", "AB FE all",
            "SIM S2A-MSI (10)", "SIM S2A-MSI 10m (4)", "SIM EnMAP (215)"]
EXPECTED_COMMIT = "6a3bf3ad180c693ab287aea39ab82a20c70f27ef"


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def load_notebook_namespace():
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    ns = {"__name__": "control_16_cells", "RUN_OVERRIDES": {"MAKE_PLOTS": False}}
    for i in NB_CELLS:
        cell = nb["cells"][i]
        assert cell["cell_type"] == "code", i
        exec(compile("".join(cell["source"]), f"control_16 cell {i}", "exec"), ns)
    return ns


def main():
    t0 = time.time()
    if OUT_DIR.exists():
        raise FileExistsError(f"{OUT_DIR} exists; bump the version instead of overwriting")
    os.chdir(REPO)                       # the notebook finds REPO_ROOT from the cwd
    run_meta = json.loads((RUN_DIR / "run_metadata.json").read_text(encoding="utf-8"))
    assert run_meta["git_commit"] == EXPECTED_COMMIT
    ns = load_notebook_namespace()
    # same inputs as the run
    assert ns["SPLIT_MD5"] == run_meta["split_md5"], "split differs from the run's"
    assert ns["TABLE_MD5"] == run_meta["table_md5"], "table differs from the run's"
    assert not ns["SMOKE_TEST"]
    fit_records = json.loads((RUN_DIR / "fit_records.json").read_text(encoding="utf-8"))
    preds = pd.read_csv(RUN_DIR / "predictions.csv.gz")
    preds = preds[preds.rf_config == "RF Standard"]

    X_np, y_all, meta = ns["X_np"], ns["y_all"], ns["meta"]
    CLASS_IDS, RS = ns["CLASS_IDS"], ns["RANDOM_STATE"]
    from sklearn.ensemble import RandomForestClassifier
    fp, ss = ns["fp"], ns["ss"]
    specs = {s["label"]: s for s in ns["DATASET_SPECS"]}

    rows, all_ok = [], True
    for label in VARIANTS:
        spec = specs[label]
        safe = ns["safe_name"](label)
        for fit_name, tr_mask, ev_mask, ev_set in ns["FIT_PLAN"]:
            tf = time.time()
            tr_rows = np.flatnonzero(tr_mask)
            bal = tr_rows[ns["undersample_rows"](y_all[tr_rows], RS)]
            ev_rows = np.flatnonzero(ev_mask)
            y_tr = y_all[bal]
            X_tr, X_ev, transformer, _ = ns["build_representation"](spec, X_np[bal], y_tr, X_np[ev_rows], RS)
            rf = RandomForestClassifier(n_jobs=-1, random_state=RS)
            rf.fit(X_tr, y_tr)
            prob = np.zeros((len(ev_rows), len(CLASS_IDS)))
            prob[:, np.searchsorted(CLASS_IDS, rf.classes_)] = rf.predict_proba(X_ev)
            pred = rf.predict(X_ev)

            rec = dict(variant=label, fit=fit_name, eval_set=ev_set, n_train_balanced=len(bal), n_eval=len(ev_rows))
            fpr = ns["rf_fingerprint"](rf)
            rec["fingerprint"] = fpr
            rec["fingerprint_equal"] = fpr == fit_records[label][fit_name]["fingerprints"]["RF Standard"]
            ref = preds[(preds.representation == label) & (preds.fit == fit_name)]
            rec["rows_equal"] = bool(np.array_equal(ref.row_id.values, meta.row_id.values[ev_rows]))
            rec["prob_equal"] = bool(rec["rows_equal"] and np.array_equal(
                ref[[f"prob_{c}" for c in CLASS_IDS]].values, prob))
            rec["pred_equal"] = bool(rec["rows_equal"] and np.array_equal(ref.pred.values, pred))
            saved_tf = (RUN_DIR / ("transformers" if fit_name == "final" else Path("folds") / fit_name / "transformers")
                        / f"{safe}.joblib")
            if transformer is None:
                rec["transformer_equal"] = "n/a"
            else:
                st = joblib.load(saved_tf)
                xin = X_np[ev_rows]
                if spec.get("srf") is not None:
                    xin = ns["SIM_OPS"][spec["srf"]].transform(xin)
                rec["transformer_equal"] = bool(np.array_equal(st.transform(xin), transformer.transform(xin)))
            assert np.array_equal(rf.classes_, CLASS_IDS)
            if spec.get("srf") is not None:
                pipe = ss.make_pipeline(rf, ns["SIM_OPS"][spec["srf"]], features=transformer)
            else:
                pipe = fp.make_pipeline(rf, ds=spec["ds"], features=transformer, n_bands=X_np.shape[1])
            rec["pipeline_equal"] = bool(np.array_equal(pipe.predict_proba(X_np[ev_rows]), prob)
                                         and np.array_equal(pipe.predict(X_np[ev_rows]), pred))
            passed = all(rec[k] is True or rec[k] == "n/a" for k in
                         ["fingerprint_equal", "rows_equal", "prob_equal", "pred_equal", "transformer_equal",
                          "pipeline_equal"])
            rec["path"], rec["bytes"], rec["md5"], rec["reload_equal"] = "", None, "", None
            if fit_name != "final" and passed:
                path = OUT_DIR / "pipelines" / fit_name / safe / "RF_Standard.joblib"
                path.parent.mkdir(parents=True, exist_ok=True)
                joblib.dump(pipe, path, compress=3)
                back = joblib.load(path)
                rec["reload_equal"] = bool(np.array_equal(back.predict_proba(X_np[ev_rows]), prob)
                                           and np.array_equal(back.predict(X_np[ev_rows]), pred))
                passed = passed and rec["reload_equal"]
                rec["path"] = str(path.relative_to(OUT_DIR)).replace("\\", "/")
                rec["bytes"], rec["md5"] = path.stat().st_size, md5(path)
            rec["passed"] = passed
            all_ok &= passed
            rows.append(rec)
            print(f"[{label}] {fit_name:<5} n_eval {len(ev_rows):5d} | fingerprint {rec['fingerprint_equal']} "
                  f"prob {rec['prob_equal']} pred {rec['pred_equal']} transformer {rec['transformer_equal']} "
                  f"pipeline {rec['pipeline_equal']} reload {rec['reload_equal']} -> {'PASS' if passed else 'FAIL'} "
                  f"({time.time() - tf:.1f}s)", flush=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    man = pd.DataFrame(rows)
    man.to_csv(OUT_DIR / "fold_pipelines_manifest.csv", index=False)
    import sklearn
    meta_out = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "script": "Pipeline_continuity_tests/Phase3/regen_fold_pipelines_v01.py",
        "source_run": RUN_DIR.name, "source_run_commit": run_meta["git_commit"],
        "notebook": NOTEBOOK.name, "notebook_md5": md5(NOTEBOOK), "notebook_cells_executed": NB_CELLS,
        "variants": VARIANTS, "rf_config": "RF Standard", "SEED": int(RS),
        "split_md5": ns["SPLIT_MD5"], "table_md5": ns["TABLE_MD5"],
        "checks": ["fingerprint == fit_records.json", "prob/pred == predictions.csv.gz (np.array_equal)",
                   "transformer output == saved fold transformer", "Pipeline == RF path", "joblib reload == RF path"],
        "all_passed": bool(all_ok),
        "failed": man.loc[~man.passed, ["variant", "fit"]].values.tolist(),
        "versions": {"python": sys.version.split()[0], "numpy": np.__version__, "sklearn": sklearn.__version__,
                     "joblib": joblib.__version__},
        "minutes": round((time.time() - t0) / 60, 2),
    }
    (OUT_DIR / "fold_pipelines_metadata.json").write_text(json.dumps(meta_out, indent=1))
    print(f"\n{int(man.passed.sum())}/{len(man)} fits PASS; all_passed={all_ok}; "
          f"{(man.path != '').sum()} fold pipelines saved to {OUT_DIR.name}; {meta_out['minutes']} min")


if __name__ == "__main__":
    main()
