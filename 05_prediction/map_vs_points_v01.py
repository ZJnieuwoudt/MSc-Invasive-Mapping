"""Phase 3: full-run check that map mode == points mode at the holdout rows (final fit), read-only.

Run in BioScape_SK_202511:
    python map_vs_points_v01.py <points run folder> <map root>
For every fold-0 row x 9 representations x {native, 10, 20, 30, 60 m}:
  1. map_rows.csv (map mode) prob_0..5 == predictions_rows.csv (points mode) prob_0..5, exactly (round_trip parsing)
  2. the same cell (row/col) in both modes
  3. map_class == points predicted (valid cells); map_class in {6 Unclassified, 255 NoData} where points has
     status coarse_invalid
  4. GeoTIFF read-back: the classified raster value at the cell == map_class
Writes <map root>/map_vs_points_check.csv (one line per representation x resolution). Exit 0 = all equal.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

sys.path.insert(0, str(Path(__file__).resolve().parent))
from classify_hypercube_v_1_1_1 import safe_name   # noqa: E402

PC = [f"prob_{c}" for c in range(6)]


def main():
    run, root = Path(sys.argv[1]), Path(sys.argv[2])
    pts = pd.read_csv(run / "predictions_rows.csv", float_precision="round_trip")
    pts = pts[pts.fit == "final"]
    mp = pd.concat([pd.read_csv(p, float_precision="round_trip") for p in sorted((root / "cubes").glob("*/map_rows.csv"))],
                   ignore_index=True)
    mp = mp[mp.fit == "final"]
    key = ["row_id", "scid", "representation", "resolution"]
    m = pts.merge(mp, on=key, how="left", suffixes=("_pts", "_map"), indicator=True)
    out, n_bad = [], 0
    for (rep, res), g in m.groupby(["representation", "resolution"], sort=False):
        valid = g.status != "coarse_invalid"
        rec = {"representation": rep, "resolution": res, "n_rows": len(g), "n_valid": int(valid.sum()),
               "missing_in_map": int((g._merge != "both").sum())}
        rec["same_cell"] = bool(np.array_equal(g.coarse_row.values, g.cell_row.values)
                                and np.array_equal(g.coarse_col.values, g.cell_col.values))
        a = g.loc[valid, [c + "_pts" for c in PC]].values
        b = g.loc[valid, [c + "_map" for c in PC]].values
        rec["prob_bit_identical"] = bool(np.array_equal(a, b))
        rec["class_equal"] = bool(np.array_equal(g.loc[valid, "predicted"].values.astype(int),
                                                 g.loc[valid, "map_class"].values.astype(int)))
        rec["invalid_map_classes"] = str(sorted(g.loc[~valid, "map_class"].astype(int).unique().tolist()))
        rec["invalid_ok"] = bool(g.loc[~valid, "map_class"].isin([6, 255]).all())
        # raster read-back
        mism = 0
        for scid, gs in g.groupby("scid"):
            tif = root / "cubes" / scid / "maps" / scid / safe_name(rep) / f"{scid}_{safe_name(rep)}_{res}_classified.tif"
            with rasterio.open(tif) as src:
                arr = src.read(1)
            mism += int((arr[gs.cell_row.values.astype(int), gs.cell_col.values.astype(int)]
                         != gs.map_class.values.astype(int)).sum())
        rec["raster_mismatch"] = mism
        rec["PASS"] = (rec["missing_in_map"] == 0 and rec["same_cell"] and rec["prob_bit_identical"]
                       and rec["class_equal"] and rec["invalid_ok"] and mism == 0)
        n_bad += not rec["PASS"]
        out.append(rec)
    df = pd.DataFrame(out)
    df.to_csv(root / "map_vs_points_check.csv", index=False)
    print(df.to_string())
    print(f"map vs points: {len(df) - n_bad}/{len(df)} PASS; rows compared {int(df.n_rows.sum())}")
    sys.exit(1 if n_bad else 0)


if __name__ == "__main__":
    main()
