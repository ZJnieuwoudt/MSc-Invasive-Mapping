"""Phase 6 task 1c (v01): inclusion-mask report (statistics only; no geometry is exported or vectorised).

Env: base_geo (h5py for cube grids).   Usage:  python qc_mask_v01.py <out_dir>   (reads <out_dir>/points_v01.csv)
Reports: CRS, resolution, extent, dtype, nodata tag, unique values + pixel counts; alignment with every usable cube's
native grid and with its 10 m target grid (resample_v01 anchors coarse grids at the cube's outer top-left corner);
mask value at every point (counts per class x status x value).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from pyproj import CRS

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from common.preprocessing import EXCLUDED_CUBES, cube_grid, reproject_points  # noqa: E402
from common import config as C  # noqa: E402

MASK = C.path("inclusion_mask")
CUBES = C.path("cubes_dir")


def main(out):
    out = Path(out)
    L = []

    def say(*a):
        s = " ".join(str(x) for x in a)
        print(s)
        L.append(s)

    with rasterio.open(MASK) as m:
        a = m.read(1, masked=False)
        say(f"file {MASK.name}; driver {m.driver}; CRS EPSG {m.crs.to_epsg()} ({m.crs.to_string()[:40]}); "
            f"dtype {m.dtypes[0]}; nodata tag {m.nodata}; shape {m.height} x {m.width}; res {m.res}; "
            f"bounds {tuple(round(v, 3) for v in m.bounds)}; transform {tuple(m.transform)[:6]}")
        say(f"internal mask flags {m.mask_flag_enums}; colorinterp {m.colorinterp}; overviews {m.overviews(1)}; "
            f"tags {m.tags()} ; band tags {m.tags(1)}")
        try:
            cmap = m.colormap(1)
            say(f"colormap entries (first 4): {list(cmap.items())[:4]}")
        except ValueError:
            say("no colormap")
        mcrs, mtr, mres, mbounds, mnod = m.crs, m.transform, m.res, m.bounds, m.nodata
    vals, cnt = np.unique(a, return_counts=True)
    vc = pd.DataFrame({"value": vals, "pixels": cnt, "share_pct": 100 * cnt / a.size,
                       "is_nodata_tag": vals == mnod if mnod is not None else False})
    vc.to_csv(out / "mask_values_v01.csv", index=False)
    say("unique values (all pixels):\n" + vc.to_string(index=False))

    # ── alignment with cube grids ───────────────────────────────────────────────────────────────────────────────
    rows = []
    for p in sorted(CUBES.glob("*.nc")):
        name = p.stem
        if any(e in name for e in EXCLUDED_CUBES):
            continue
        g = cube_grid(p)
        e, n = g["easting"], g["northing"]
        dx, dy = abs(e[-1] - e[0]) / (len(e) - 1), abs(n[-1] - n[0]) / (len(n) - 1)
        x0, y0 = float(e.min()) - dx / 2, float(n.max()) + dy / 2   # outer top-left corner = 10 m target-grid anchor
        x1, y1 = float(e.max()) + dx / 2, float(n.min()) - dy / 2
        epsg = CRS.from_wkt(g["crs_wkt"]).to_epsg()
        same = epsg == mcrs.to_epsg()
        r = {"cube": name, "epsg": epsg, "px_m": abs(dx), "same_crs_as_mask": same,
             "rotation_free": True}
        if same:
            r["x0_offset_mod_mask_m"] = (x0 - mtr.c) % mres[0]
            r["y0_offset_mod_mask_m"] = (mtr.f - y0) % mres[1]
            r["mask_px_per_native_px"] = mres[0] / abs(dx)
            r["margin_left_m"], r["margin_right_m"] = x0 - mbounds.left, mbounds.right - x1
            r["margin_top_m"], r["margin_bottom_m"] = mbounds.top - y0, y1 - mbounds.bottom
            r["inside_mask_bounds"] = bool(min(r["margin_left_m"], r["margin_right_m"], r["margin_top_m"],
                                               r["margin_bottom_m"]) >= 0)
        rows.append(r)
    al = pd.DataFrame(rows)
    al.to_csv(out / "mask_cube_alignment_v01.csv", index=False)
    say(f"\nusable cubes {len(al)}; CRS: {al.epsg.value_counts().to_dict()}")
    s = al[al.same_crs_as_mask]
    if len(s):
        say(f"same-CRS cubes {len(s)}: native px {s.px_m.min():.2f}-{s.px_m.max():.2f} m; "
            f"x0 offset mod {mres[0]} m: min {s.x0_offset_mod_mask_m.min():.3f} max {s.x0_offset_mod_mask_m.max():.3f}; "
            f"y0 offset: min {s.y0_offset_mod_mask_m.min():.3f} max {s.y0_offset_mod_mask_m.max():.3f}; "
            f"cubes with offset < 0.01 m on both axes: "
            f"{int(((np.minimum(s.x0_offset_mod_mask_m, mres[0] - s.x0_offset_mod_mask_m) < 0.01) & (np.minimum(s.y0_offset_mod_mask_m, mres[1] - s.y0_offset_mod_mask_m) < 0.01)).sum())}; "
            f"cubes fully inside mask bounds: {int(s.inside_mask_bounds.sum())}")

    # ── mask value at points ────────────────────────────────────────────────────────────────────────────────────
    pts = pd.read_csv(out / "points_v01.csv")
    x, y = reproject_points(pts.x.to_numpy(), pts.y.to_numpy(), "EPSG:32734", mcrs.to_wkt())
    inv = ~mtr
    c, r = inv * (np.asarray(x), np.asarray(y))
    c, r = np.floor(c).astype(int), np.floor(r).astype(int)
    inside = (r >= 0) & (r < a.shape[0]) & (c >= 0) & (c < a.shape[1])
    v = np.full(len(pts), -1, dtype=np.int64)
    v[inside] = a[r[inside], c[inside]]
    pts["mask_value"] = np.where(inside, v, -1)   # -1 = outside the mask raster extent
    pts[["TARGET_FID", "cls", "point_status", "fold", "cluster", "mask_value"]].to_csv(
        out / "mask_value_at_points_v01.csv", index=False)
    t = pts.groupby(["point_status", "cls", "mask_value"]).size().unstack("mask_value", fill_value=0)
    t.to_csv(out / "mask_value_by_class_v01.csv")
    say("\nmask value at points (-1 = outside raster extent), status x class:\n" + t.to_string())
    t2 = pts[pts.point_status == "ok"].groupby(["cluster", "mask_value"]).size().unstack(fill_value=0)
    say("\nok points, cluster x mask value:\n" + t2.to_string())
    (out / "qc_mask_log_v01.txt").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1])
