"""Phase 6 (v01): ok points that fall on inclusion-mask value 0, with the distance to the nearest value-1 pixel.

Env: BioScape_SK_202511.  Usage: python qc_mask_points_v01.py <quick_dir>  (reads mask_value_at_points_v01.csv,
points_v01.csv). Distance = shortest distance from the point to the edge of any value-1 pixel (10 m squares),
searched in a +-3 km window; per-pixel only, no geometry is written.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import config as C  # noqa: E402
MASK = C.path("inclusion_mask")
SEARCH_M = 3000.0


def main(q):
    q = Path(q)
    mv = pd.read_csv(q / "mask_value_at_points_v01.csv")
    pts = pd.read_csv(q / "points_v01.csv")[["TARGET_FID", "x", "y", "admin3", "n_rows_ok"]]
    sel = mv[(mv.point_status == "ok") & (mv.mask_value == 0)].merge(pts, on="TARGET_FID")
    out = []
    with rasterio.open(MASK) as m:
        assert m.crs.to_epsg() == 32734
        res = m.res[0]
        for _, r in sel.iterrows():
            col, row = ~m.transform * (r.x, r.y)
            n = int(SEARCH_M / res)
            c0, r0 = int(np.floor(col)) - n, int(np.floor(row)) - n
            a = m.read(1, window=Window(c0, r0, 2 * n + 1, 2 * n + 1), boundless=True, fill_value=0)
            rr, cc = np.nonzero(a == 1)
            if len(rr) == 0:
                d = np.inf
            else:
                xl = m.transform.c + (c0 + cc) * res
                yt = m.transform.f - (r0 + rr) * res
                dx = np.maximum(np.maximum(xl - r.x, r.x - (xl + res)), 0)
                dy = np.maximum(np.maximum((yt - res) - r.y, r.y - yt), 0)
                d = float(np.sqrt(dx ** 2 + dy ** 2).min())
            out.append({"TARGET_FID": r.TARGET_FID, "class": r.cls, "fold": r.fold, "cluster": r.cluster,
                        "local_municipality": r.admin3, "n_rows_ok": r.n_rows_ok,
                        "dist_to_nearest_include_px_m": round(d, 1)})
    out = pd.DataFrame(out).sort_values(["class", "TARGET_FID"])
    out.to_csv(q / "mask0_ok_points_v01.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1])
