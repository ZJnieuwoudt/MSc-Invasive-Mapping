"""Phase 4, optional task B: date / class confound (F14). Descriptive only; no models trained, no tests.

Run in BioScape_SK_202511:
    python 06_statistics/date_confound_v01.py
Writes <outputs_dir>/date_confound_v01_<timestamp>/ :
  recall_by_date.csv   per class x acquisition date: rows, points, blocks, recall (row level, pooled OOF) for Raw and LDA
  refl_by_date.csv     P and E: mean reflectance over the canonical bands 412-565 nm by date (row mean, SD, n),
                       plus the per-band means (wide)
  date_confound_v01.md the two tables in markdown
Date = scid[3:11] (AVIRIS-NG flight line date). Rows = split_metadata_v02 ok rows (5,911).
"""
import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
import sys  # noqa: E402
sys.path.insert(0, str(REPO))
from common import config as C  # noqa: E402
RUN16 = C.path("scoring_dir") / C.run("control16")
SPLIT = C.path("splits_dir") / "split_metadata_v02.json"
TABLE = C.path("tables_dir") / "training_table_v05_20261118.csv"
CANON = REPO / "common" / "canonical_bands_v03.json"
OUT_ROOT = C.path("outputs_dir")
CLASS_SHORT = {0: "P", 1: "E", 2: "A", 3: "IF", 4: "FB", 5: "RV"}
WL_LO, WL_HI = 412.0, 565.0


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def main():
    out = OUT_ROOT / f"date_confound_v01_{datetime.now():%Y%m%d_%H%M%S}"
    out.mkdir(parents=True, exist_ok=False)
    rows = pd.DataFrame(json.loads(SPLIT.read_text(encoding="utf-8"))["rows"])
    rows["date"] = rows.scid.str[3:11]
    pred = pd.read_csv(RUN16 / "predictions.csv.gz", float_precision="round_trip")
    pred = pred[pred.rf_config == "RF Standard"]

    # recall by date x class (row level, pooled OOF)
    recs = []
    for rep in ["Raw (~5.0nm)", "LDA"]:
        p = pred[pred.representation == rep].set_index("row_id").loc[rows.row_id]
        assert (p.true.values == rows.class_id.values).all()
        d = rows.assign(correct=(p.pred.values == p.true.values))
        for (c, dt), g in d.groupby(["class_id", "date"]):
            recs.append({"representation": rep, "class": CLASS_SHORT[c], "date": dt, "n_rows": len(g),
                         "n_points": g.TARGET_FID.nunique(), "n_blocks": g.block_id.nunique(),
                         "recall": g.correct.mean()})
        for c, g in d.groupby("class_id"):
            recs.append({"representation": rep, "class": CLASS_SHORT[c], "date": "ALL", "n_rows": len(g),
                         "n_points": g.TARGET_FID.nunique(), "n_blocks": g.block_id.nunique(),
                         "recall": g.correct.mean()})
    rec = pd.DataFrame(recs)
    rec.to_csv(out / "recall_by_date.csv", index=False)

    # mean reflectance 412-565 nm for P and E by date
    wl = np.array(json.loads(CANON.read_text(encoding="utf-8"))["wavelengths_nm"])
    wl_sel = wl[(wl >= WL_LO) & (wl <= WL_HI)]
    head = pd.read_csv(TABLE, nrows=0).columns
    num = {}
    for col in head:
        try:
            num[col] = float(col)
        except ValueError:
            pass
    cols = []
    for w in wl_sel:
        best = min(num, key=lambda c: abs(num[c] - w))
        assert abs(num[best] - w) < 0.01, (w, best)
        cols.append(best)
    t = pd.read_csv(TABLE, usecols=["row_id", "TARGET_FID", "scid", "class_id", "status"] + cols,
                    float_precision="round_trip")
    t = t.set_index("row_id").loc[rows.row_id]
    assert (t.status == "ok").all() and (t.class_id.values == rows.class_id.values).all()
    X = t[cols].values.astype(np.float32).astype(np.float64)  # float32 storage cast, as in common/preprocessing.py
    rows_pe = rows.assign(refl=X.mean(axis=1))
    band = pd.DataFrame(X, columns=[f"{w:.1f}" for w in wl_sel])
    band[["class_id", "date"]] = rows[["class_id", "date"]].values
    rr = []
    for (c, dt), g in rows_pe[rows_pe.class_id.isin([0, 1])].groupby(["class_id", "date"]):
        rr.append({"class": CLASS_SHORT[c], "date": dt, "n_rows": len(g), "n_points": g.TARGET_FID.nunique(),
                   "n_blocks": g.block_id.nunique(), "mean_refl_412_565": g.refl.mean(), "sd_rows": g.refl.std(ddof=1)})
    refl = pd.DataFrame(rr)
    bm = band[band.class_id.isin([0, 1])].groupby(["class_id", "date"]).mean().reset_index()
    bm["class"] = bm.class_id.map(CLASS_SHORT)
    refl = refl.merge(bm.drop(columns="class_id"), on=["class", "date"])
    refl.to_csv(out / "refl_by_date.csv", index=False)

    L = ["# Date / class confound (F14) — descriptive\n",
         f"Pooled OOF, row level, RF Standard (control_16). Bands: {len(wl_sel)} canonical bands "
         f"{wl_sel.min():.1f}–{wl_sel.max():.1f} nm.\n", "## Recall by acquisition date (Raw / LDA)\n",
         "| Class | Date | rows | points | blocks | recall Raw | recall LDA |", "|---|---|---|---|---|---|---|"]
    piv = rec.pivot_table(index=["class", "date", "n_rows", "n_points", "n_blocks"], columns="representation",
                          values="recall").reset_index()
    piv["ord"] = piv["class"].map({v: k for k, v in CLASS_SHORT.items()})
    for r in piv.sort_values(["ord", "date"]).itertuples(index=False):
        L.append(f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} | {r[4]} | {r[6]:.3f} | {r[5]:.3f} |")
    L += ["", "## P and E: mean reflectance 412–565 nm by date\n",
          "| Class | Date | rows | points | blocks | mean refl. | SD (rows) |", "|---|---|---|---|---|---|---|"]
    for r in refl.itertuples():
        L.append(f"| {r[1]} | {r.date} | {r.n_rows} | {r.n_points} | {r.n_blocks} | {r.mean_refl_412_565:.4f} | "
                 f"{r.sd_rows:.4f} |")
    (out / "date_confound_v01.md").write_text("\n".join(L), encoding="utf-8")
    (out / "run_metadata.json").write_text(json.dumps({
        "created": datetime.now().isoformat(timespec="seconds"), "script": "Pipeline_continuity_tests/Phase4/date_confound_v01.py",
        "script_md5": md5(__file__), "table_md5": md5(TABLE), "split_md5": md5(SPLIT),
        "predictions_md5": md5(RUN16 / "predictions.csv.gz"), "bands_nm": [float(w) for w in wl_sel]}, indent=2),
        encoding="utf-8")
    print("\n".join(L))
    print("OUTPUT", out)


if __name__ == "__main__":
    main()
