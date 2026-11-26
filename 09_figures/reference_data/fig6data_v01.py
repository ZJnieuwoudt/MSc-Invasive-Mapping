"""Shared read-only loaders and map furniture for the Phase 6 figures (v01). Env: BioScape_SK_202511.

Inputs (read-only): Phase 6 quick-check run (points, clusters, aerial tile index), C18 run, Phase 3 points run
(own-fold predictions, fine grids), map_full (final-fit classified GeoTIFFs), NGI 0.5 m RGB original tiles,
quicklook footprints, admin boundaries. Nothing here writes outside the figure folders.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from common import config as C  # noqa: E402
from common import figstyle_v01 as S  # noqa: E402

OUT_ROOT = C.path("outputs_dir")
QUICK = OUT_ROOT / C.run("reference_checks")
C18 = OUT_ROOT / C.run("c18_scores")
CH4 = OUT_ROOT / C.run("points_full")
MAPS = OUT_ROOT / C.run("map_full") / "cubes"
STATS = OUT_ROOT / C.run("stats")
AERIAL_ROOT = C.path("aerials_dir")
QL = C.path("quicklooks_dir")
MASK = C.path("inclusion_mask")
ADMIN = C.path("admin_boundaries_dir")
SPLIT = C.path("splits_dir") / "split_metadata_v02.json"
TABLE = C.path("tables_dir") / "training_table_v05_20261118.csv"
FIG_ROOT = C.path("figures_dir")
FLIGHT_YEAR = 2023

# inset groups (user, 2026-11-22)
GROUPS = {1: ("Cape Town–Malmesbury", ["K01", "K02", "K03"]),
          2: ("Worcester–Theewaterskloof", ["K04", "K05", "K06"]),
          3: ("Hermanus–Bredasdorp", ["K07", "K08"]),
          4: ("Swellendam", ["K09", "K10"]),
          5: ("Mossel Bay", ["K11", "K12"]),
          6: ("George–Tsitsikamma", ["K13", "K14", "K15", "K16", "K17"])}
CLUSTER_GROUP = {k: g for g, (_, ks) in GROUPS.items() for k in ks}
MAP_DIR = {"Raw (~5.0nm)": "Raw_5.0nm", "LDA": "LDA", "AB FE all": "AB_FE_all", "PCA": "PCA"}


def read_csv(p, **kw):
    return pd.read_csv(p, float_precision="round_trip", low_memory=False, **kw)


def points():
    p = read_csv(QUICK / "points_v01.csv")
    p["group"] = p.cluster.map(CLUSTER_GROUP)
    return p


def fine_grids():
    return json.loads((CH4 / "run_metadata.json").read_text())["fine_grids"]


def map_path(scid, rep, res):
    d = MAP_DIR[rep]
    return MAPS / scid / "maps" / scid / d / f"{scid}_{d}_{res}_classified.tif"


def cube_crs(scid):
    import rasterio
    with rasterio.open(map_path(scid, "Raw (~5.0nm)", "native")) as s:
        return s.crs, s.transform, (s.height, s.width)


def check_grid(scid):
    """Gate: the native map raster's transform equals the Phase 3 fine grid (x0, y0, dx, dy)."""
    g = fine_grids()[scid]
    crs, tr, shape = cube_crs(scid)
    assert abs(tr.a - g["dx"]) < 1e-6 and abs(-tr.e - g["dy"]) < 1e-6, (scid, tr, g)
    assert abs(tr.c - g["x0"]) < 1e-6 and abs(tr.f - g["y0"]) < 1e-6, (scid, tr, g)
    assert shape == (g["ny"], g["nx"])
    return g, crs


def cell_of(g, target, x, y):
    """(row, col, x_left, y_top, size) of the resample_v01 cell containing (x, y) in the cube CRS."""
    if target is None:
        c = int(np.floor((x - g["x0"]) / g["dx"]))
        r = int(np.floor((g["y0"] - y) / g["dy"]))
        return r, c, g["x0"] + c * g["dx"], g["y0"] - r * g["dy"], (g["dx"], g["dy"])
    c = int(np.floor((x - g["x0"]) / target))
    r = int(np.floor((g["y0"] - y) / target))
    return r, c, g["x0"] + c * target, g["y0"] - r * target, (target, target)


# ── aerial photos ──────────────────────────────────────────────────────────────────────────────────────────────────
_TILES = None


def aerial_tiles():
    global _TILES
    if _TILES is None:
        import geopandas as gpd
        t = gpd.read_file(QUICK / "aerial_tiles_v01.gpkg")
        _TILES = t[(t.source == "original") & (t.bands == 3)].copy()
    return _TILES


def aerial_rgb(bounds, dst_crs, res=0.5):
    """Mosaic of the 0.5 m RGB original tiles warped (bilinear, display only) onto a north-up grid in dst_crs.

    bounds = (left, bottom, right, top) in dst_crs. Returns (rgb uint8 (h, w, 3), extent, years set, tile names,
    covered fraction)."""
    import geopandas as gpd
    import rasterio
    from pyproj import Transformer
    from rasterio.warp import Resampling, reproject
    from shapely.geometry import box
    from rasterio.transform import from_origin
    left, bottom, right, top = bounds
    w, h = int(round((right - left) / res)), int(round((top - bottom) / res))
    dst_tr = from_origin(left, top, res, res)
    out = np.zeros((3, h, w), dtype=np.float32)
    filled = np.zeros((h, w), dtype=bool)
    win = gpd.GeoSeries([box(*bounds)], crs=dst_crs).to_crs(32734).iloc[0]
    t = aerial_tiles()
    hit = t[t.intersects(win)]
    years, names = set(), []
    for _, r in hit.iterrows():
        with rasterio.open(AERIAL_ROOT / r.path) as s:
            tr = Transformer.from_crs(dst_crs, s.crs, always_xy=True)
            xs, ys = tr.transform([left, right, left, right], [bottom, bottom, top, top])
            pad = 10
            win_src = rasterio.windows.from_bounds(min(xs) - pad, min(ys) - pad, max(xs) + pad, max(ys) + pad,
                                                   s.transform).intersection(
                rasterio.windows.Window(0, 0, s.width, s.height))
            arr = s.read([1, 2, 3], window=win_src).astype(np.float32)
            if arr.size == 0:
                continue
            src_tr = s.window_transform(win_src)
            tmp = np.full((3, h, w), np.nan, dtype=np.float32)
            for b in range(3):
                reproject(arr[b], tmp[b], src_transform=src_tr, src_crs=s.crs, dst_transform=dst_tr,
                          dst_crs=dst_crs, resampling=Resampling.bilinear, src_nodata=None, dst_nodata=np.nan)
            ok = np.isfinite(tmp).all(0) & ~filled & (tmp.sum(0) > 0)
            out[:, ok] = tmp[:, ok]
            filled |= ok
            if ok.any():
                years.add(str(r.year))
                names.append(Path(r.path).name)
    rgb = np.clip(np.moveaxis(out, 0, -1), 0, 255).astype(np.uint8)
    return rgb, (left, right, bottom, top), years, names, float(filled.mean()), filled


def stretch(rgb, filled, lo=1, hi=99):
    """Linear per-band percentile stretch (display only) over the filled pixels."""
    out = rgb.astype(np.float32)
    for b in range(3):
        v = out[..., b][filled]
        if v.size:
            a, z = np.percentile(v, [lo, hi])
            out[..., b] = np.clip((out[..., b] - a) / max(z - a, 1), 0, 1)
    out[~filled] = 1.0
    return out


# ── map furniture ──────────────────────────────────────────────────────────────────────────────────────────────────
def scale_bar(ax, length_m, label=None, loc=(0.05, 0.06), color="white", halo="black", fs=6, lw=2.0):
    """Scale bar in data units (projected metres), anchored at axes fraction loc."""
    import matplotlib.patheffects as pe
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    xa = x0 + loc[0] * (x1 - x0)
    ya = y0 + loc[1] * (y1 - y0)
    eff = [pe.Stroke(linewidth=lw + 1.4, foreground=halo), pe.Normal()]
    ax.plot([xa, xa + length_m], [ya, ya], color=color, lw=lw, solid_capstyle="butt", path_effects=eff, zorder=20)
    lab = label or (f"{length_m / 1000:g} km" if length_m >= 1000 else f"{length_m:g} m")
    ax.text(xa + length_m / 2, ya + 0.025 * (y1 - y0), lab, ha="center", va="bottom", fontsize=fs, color=color,
            path_effects=[pe.withStroke(linewidth=1.5, foreground=halo)], zorder=20)


def north_arrow(ax, loc=(0.92, 0.80), size=0.12, color="white", halo="black", fs=6.5):
    import matplotlib.patheffects as pe
    eff = [pe.withStroke(linewidth=1.5, foreground=halo)]
    ax.annotate("N", xy=(loc[0], loc[1] + size), xytext=(loc[0], loc[1]), xycoords="axes fraction",
                ha="center", va="top", fontsize=fs, color=color, fontweight="bold", path_effects=eff,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.0, path_effects=eff), zorder=21)


def class_marker(ax, x, y, cls, size=30, edge="white", hollow=False, zorder=15, lw=0.6):
    c = S.CLASS_COLORS[cls]
    ax.scatter([x], [y], s=size, marker=S.CLASS_MARKERS[cls], facecolor="none" if hollow else c,
               edgecolor=c if hollow else edge, linewidth=lw, zorder=zorder)
