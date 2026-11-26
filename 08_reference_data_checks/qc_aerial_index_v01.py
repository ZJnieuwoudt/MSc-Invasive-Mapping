"""Phase 6 task 1c (v01): NGI aerial-photo tile index + coverage of points / clusters / flight lines.

Env: BioScape_SK_202511.   Usage:  python qc_aerial_index_v01.py <out_dir>   (reads <out_dir>/points_v01.csv)
Reads raster HEADERS only (rasterio) from the extracted folders, and zip member lists (zipfile.namelist / file_size)
without extracting anything. Read-only on RectifiedAerials.
Outputs: aerial_tiles_v01.gpkg (footprints in EPSG:32734) + .csv, aerial_zips_v01.csv, aerial_coverage_*.csv.
"""
import re
import sys
import zipfile
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from shapely import segmentize
from shapely.geometry import box
from shapely.ops import transform as shp_transform
from shapely.ops import unary_union

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import config as C  # noqa: E402
ROOT = C.path("aerials_dir")
QL = C.path("quicklooks_dir")
RASTER_EXT = {".tif", ".sid", ""}
NAME_RE = re.compile(r"^(?P<sheet>\d{4}[A-D]{2})_(?P<tile>\d{2}(?:_\d{2})?)(?:_(?P<sheet2>\d{4}[A-D]{2})_(?P<tile2>\d+))?"
                     r"_(?P<year>\d{4})_(?P<job>\d+)_RGB_RECT$", re.I)


def is_raster(p):
    if p.suffix.lower() in (".tif", ".sid"):
        return True
    return p.suffix == "" and p.is_file() and p.stat().st_size > 1_000_000   # ReProjected_BS: GeoTIFFs without extension


def parse(stem):
    m = NAME_RE.match(stem)
    return m.groupdict() if m else {}


def main(out):
    out = Path(out)
    rows, geoms = [], []
    for p in sorted(ROOT.rglob("*")):
        if not p.is_file() or not is_raster(p) or p.suffix.lower() == ".zip":
            continue
        rel = p.relative_to(ROOT)
        src = "ReProjected_BS" if rel.parts[0] == "ReProjected_BS" else "original"
        r = {"path": str(rel), "folder": rel.parts[0], "source": src, "bytes": p.stat().st_size, **parse(p.stem)}
        try:
            with rasterio.open(p) as s:
                r.update(driver=s.driver, crs_epsg=s.crs.to_epsg() if s.crs else None,
                         crs_cm=(s.crs.to_dict().get("lon_0") if s.crs else None),
                         crs_wkt_short=(s.crs.to_wkt()[:60] if s.crs else None), res_x=s.res[0], res_y=s.res[1],
                         width=s.width, height=s.height, bands=s.count, dtype=s.dtypes[0], nodata=s.nodata,
                         colorinterp="/".join(c.name for c in s.colorinterp))
                tr = Transformer.from_crs(s.crs, 32734, always_xy=True)
                poly = segmentize(box(*s.bounds), max(s.bounds[2] - s.bounds[0], s.bounds[3] - s.bounds[1]) / 20)
                geoms.append(shp_transform(tr.transform, poly))
        except Exception as e:  # noqa: BLE001
            r["error"] = repr(e)[:200]
            geoms.append(None)
        rows.append(r)
        print(r["path"], r.get("res_x"), r.get("bands"), r.get("error", ""))
    t = gpd.GeoDataFrame(pd.DataFrame(rows), geometry=geoms, crs=32734)
    t["key"] = t.path.map(lambda s: Path(s).stem.upper())
    t["area_km2"] = t.geometry.area / 1e6
    t.to_file(out / "aerial_tiles_v01.gpkg", driver="GPKG")
    t.drop(columns="geometry").to_csv(out / "aerial_tiles_v01.csv", index=False)

    # ── zips: member lists only ─────────────────────────────────────────────────────────────────────────────────
    have = set(t.key)
    zr = []
    for z in sorted(ROOT.glob("*.zip")):
        try:
            with zipfile.ZipFile(z) as zf:
                infos = zf.infolist()
        except Exception as e:  # noqa: BLE001
            zr.append({"zip": z.name, "error": repr(e)[:200]})
            continue
        ras = [i for i in infos if Path(i.filename).suffix.lower() in (".tif", ".sid")]
        keys = [Path(i.filename).stem.upper() for i in ras]
        missing = [i for i, k in zip(ras, keys) if k not in have]
        zr.append({"zip": z.name, "zip_bytes": z.stat().st_size, "members": len(infos), "raster_members": len(ras),
                   "uncompressed_bytes_all": sum(i.file_size for i in infos),
                   "raster_members_already_extracted": len(ras) - len(missing),
                   "raster_members_not_extracted": len(missing),
                   "uncompressed_bytes_not_extracted": sum(i.file_size for i in missing),
                   "sheets": ",".join(sorted({parse(Path(i.filename).stem).get("sheet", "?") for i in ras})),
                   "not_extracted_examples": ";".join(Path(i.filename).name for i in missing[:5])})
        print(zr[-1]["zip"], zr[-1].get("raster_members"), zr[-1].get("raster_members_not_extracted"))
    zr = pd.DataFrame(zr)
    zr.to_csv(out / "aerial_zips_v01.csv", index=False)

    # ── coverage ────────────────────────────────────────────────────────────────────────────────────────────────
    ok = t[t.geometry.notna()]
    cov = {s: unary_union(list(d.geometry)) for s, d in ok.groupby("source")}
    cov["any"] = unary_union(list(cov.values()))
    pts = pd.read_csv(out / "points_v01.csv")
    gp = gpd.GeoDataFrame(pts, geometry=gpd.points_from_xy(pts.x, pts.y), crs=32734)
    for s, g in cov.items():
        gp[f"in_aerial_{s}"] = gp.within(g)
    # which tile(s) contain each point (original source preferred, RGB)
    j = gpd.sjoin(gp[["TARGET_FID", "geometry"]], ok[["path", "source", "year", "res_x", "bands", "geometry"]],
                  how="left", predicate="within")
    j = j.dropna(subset=["path"])
    tiles_per_pt = j.groupby("TARGET_FID").agg(n_tiles=("path", "size"),
                                               years=("year", lambda v: ",".join(sorted(set(map(str, v))))),
                                               tiles=("path", lambda v: ";".join(v)))
    gp = gp.merge(tiles_per_pt, left_on="TARGET_FID", right_index=True, how="left")
    gp.drop(columns="geometry").to_csv(out / "aerial_coverage_points_v01.csv", index=False)

    def tab(by):
        d = gp.groupby(by).agg(points=("TARGET_FID", "size"),
                               ok_points=("point_status", lambda v: int((v == "ok").sum())),
                               in_any=("in_aerial_any", "sum"),
                               in_original=("in_aerial_original", "sum"),
                               ok_in_any=("in_aerial_any", lambda v: int((v & (gp.loc[v.index, "point_status"] == "ok")).sum())),
                               holdout_ok_in_any=("in_aerial_any", lambda v: int(
                                   (v & (gp.loc[v.index, "point_status"] == "ok") & (gp.loc[v.index, "fold"] == 0)).sum())))
        if "in_aerial_ReProjected_BS" in gp:
            d["in_reprojected"] = gp.groupby(by)["in_aerial_ReProjected_BS"].sum()
        return d
    by_cluster = tab("cluster")
    by_cluster.to_csv(out / "aerial_coverage_by_cluster_v01.csv")
    by_class = tab("cls")
    by_class.to_csv(out / "aerial_coverage_by_class_v01.csv")
    by_cl_cls = gp[gp.in_aerial_any].groupby(["cluster", "cls"]).size().unstack(fill_value=0)
    by_cl_cls.to_csv(out / "aerial_coverage_cluster_class_v01.csv")
    exc = gp[gp.point_status == "excluded_sample"].groupby("in_aerial_any").size()

    # flight lines (cubes) intersecting aerial coverage
    ql = gpd.read_file(QL / "quicklooks_merged.shp")
    ql = ql.to_crs(32734)
    ql["aerial_overlap_km2"] = ql.geometry.intersection(cov["any"]).area / 1e6
    ql["area_km2"] = ql.geometry.area / 1e6
    ql.drop(columns="geometry").to_csv(out / "aerial_coverage_flightlines_v01.csv", index=False)
    dis = gpd.read_file(QL / "quicklooks_merged_disolved.shp").to_crs(32734)
    aviris = unary_union(list(dis.geometry))

    lines = [
        f"tiles indexed: {len(t)} (errors {int(t.get('error', pd.Series(dtype=str)).notna().sum()) if 'error' in t else 0})",
        "tiles by folder/source/bands/res:\n" + t.groupby(["source", "folder", "bands"]).agg(
            n=("path", "size"), res_min=("res_x", "min"), res_max=("res_x", "max"),
            years=("year", lambda v: ",".join(sorted(set(map(str, v))))),
            jobs=("job", lambda v: ",".join(sorted(set(map(str, v))))),
            crs=("crs_epsg", lambda v: ",".join(sorted(set(map(str, v))))),
            cm=("crs_cm", lambda v: ",".join(sorted(set(map(str, v))))),
            GB=("bytes", lambda v: round(v.sum() / 1e9, 2))).to_string(),
        f"keys in both original and ReProjected_BS: {len(set(t[t.source == 'original'].key) & set(t[t.source == 'ReProjected_BS'].key))}; "
        f"only ReProjected_BS: {len(set(t[t.source == 'ReProjected_BS'].key) - set(t[t.source == 'original'].key))}; "
        f"only original: {len(set(t[t.source == 'original'].key) - set(t[t.source == 'ReProjected_BS'].key))}",
        "coverage area (km2): " + ", ".join(f"{k} {v.area / 1e6:.1f}" for k, v in cov.items()),
        f"AVIRIS-NG union area {aviris.area / 1e6:.1f} km2; aerial-covered share of AVIRIS union "
        f"{100 * aviris.intersection(cov['any']).area / aviris.area:.1f} %",
        f"flight lines with any aerial overlap: {int((ql.aerial_overlap_km2 > 0).sum())} of {len(ql)}; quicklooks fields {list(ql.columns)[:12]}",
        "zips:\n" + zr.to_string(index=False),
        "coverage by cluster:\n" + by_cluster.to_string(),
        "coverage by class:\n" + by_class.to_string(),
        "points in coverage, cluster x class:\n" + by_cl_cls.to_string(),
        f"excluded_sample points in coverage: {exc.to_dict()}",
    ]
    txt = "\n\n".join(lines)
    print(txt)
    (out / "qc_aerial_log_v01.txt").write_text(txt, encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1])
