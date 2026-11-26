"""Phase 2d step 1: build the fixed SRF resampling operators (Sentinel-2 MSI, EnMAP) on the 369 canonical bands.
    python -I srf_weights_v01.py <test cube folder>        (base_geo: numpy, pandas, openpyxl, h5py)

Sources (read only, untrusted data: parsed with pandas only), in common/srf_sources/:
  s2_esa/COPE-GSEG-EOPG-TN-15-0007 - Sentinel-2 Spectral Response Functions 2024 - 4.0.xlsx
      ESA, "Sentinel-2 Spectral Response Functions", COPE-GSEG-EOPG-TN-15-0007, version 4.0 (2024-06-04),
      from https://sentiwiki.copernicus.eu/web/s2-documents (accessed 2026-11-18).
  enmapbox/enmap.csv
      EnMAP-Box (github.com/EnMAP-Box/enmap-box), enmapboxprocessing/algorithm/spectralresampling/enmap.csv at commit
      52e3c989725eaf73cf4739031a03d2e948c1b868 (main, 2026-09-02; file last changed in b77cf9ce36, 2023-09-14), accessed 2026-11-18.
Weights: SRF at the canonical centres, each row normalised to sum 1 (common/spectral_sensor_v01.py).
Band rules (fixed before looking at any classification result):
  S2  : keep B2 B3 B4 B5 B6 B7 B8 B8A B11 B12; drop B1 / B9 / B10 (60 m atmospheric bands; B10 inside 1350-1424).
  EnMAP: drop a band if < 90 % of its SRF area lies in canonical coverage, or < 2 canonical centres within +-FWHM/2.
Writes common/srf_s2_v01.{npz,json}, common/srf_enmap_v01.{npz,json}, srf_weights_v01.png and prints the report
(redirect to srf_weights_v01_output.txt). Refuses to overwrite.
"""
import datetime
import glob
import json
import sys
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))
from common import preprocessing as pp  # noqa: E402
from common import spectral_sensor_v01 as ss  # noqa: E402
from common import config as C  # noqa: E402

SRC = C.path("srf_sources_dir")
S2_XLSX = SRC / "s2_esa" / "COPE-GSEG-EOPG-TN-15-0007 - Sentinel-2 Spectral Response Functions 2024 - 4.0.xlsx"
ENMAP_CSV = SRC / "enmapbox" / "enmap.csv"
OUT_S2 = REPO / "common" / "srf_s2_v01.npz"
OUT_EN = REPO / "common" / "srf_enmap_v01.npz"
ACCESS_DATE = "2026-11-18"

S2_KEEP = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]
S2_DROP = {"B1": "443 nm coastal aerosol band, 60 m; atmospheric-correction band, not a land-surface band",
           "B9": "945 nm water-vapour band, 60 m; atmospheric-correction band",
           "B10": "1375 nm cirrus band, 60 m; atmospheric-correction band, and its SRF lies inside the dropped "
                  "1350-1424 nm canonical window"}
S2_GSD = {"B1": 60, "B2": 10, "B3": 10, "B4": 10, "B5": 20, "B6": 20, "B7": 20, "B8": 10, "B8A": 20, "B9": 60,
          "B10": 60, "B11": 20, "B12": 20}   # ESA spreadsheet, Overview sheet
COVERAGE_MIN = 0.90
MIN_CENTRES_IN_FWHM = 2
FAQ_FIRST_BAND = (418.416, 6.99561)   # EnMAP FAQ v2.8 example bandCharacterisation entry (enmap.org/data/doc/EnMAP_FAQ.pdf)

LIMITATIONS = [
    "AVIRIS-NG's own band response is not deconvolved: each simulated band = target SRF sampled at AVIRIS-NG band "
    "centres, so effectively the target SRF convolved with the AVIRIS-NG response (FWHM {avng} nm; recorded below).",
    "Target-SRF parts in the dropped canonical windows (1350-1424, 1800-1979 nm) or outside 412-2501 nm get no "
    "weight; per-band coverage is recorded.",
    "No SNR / noise, PSF / MTF, smile, radiometric quantisation or spatial (GSD) simulation; spectra are AVIRIS-NG "
    "L2A surface reflectance resampled spectrally only.",
]


def md5(p):
    return ss.file_md5(p)


def avng_fwhm(cube_dir):
    vals = []
    for fn in sorted(glob.glob(str(Path(cube_dir) / "*.nc"))):
        with h5py.File(fn, "r") as f:
            vals.append((Path(fn).name, f["reflectance/wavelength"][:].astype(float), f["reflectance/fwhm"][:].astype(float)))
    assert vals, cube_dir
    for _, w, fw in vals[1:]:
        assert np.array_equal(w, vals[0][1]) and np.array_equal(fw, vals[0][2]), "cubes differ in wavelength / fwhm"
    w, fw = vals[0][1], vals[0][2]
    canon = pp.load_canonical_wavelengths()
    idx = pp.select_bands(w, canon)
    fwc = fw[np.asarray(idx)]
    return {"cubes": [v[0] for v in vals], "fwhm_canonical_min": float(fwc.min()), "fwhm_canonical_median": float(np.median(fwc)),
            "fwhm_canonical_max": float(fwc.max()), "source": "reflectance/fwhm of the test cubes (identical in all)"}


def s2_operator(canon):
    xl = pd.ExcelFile(S2_XLSX)
    out = {}
    for plat in ("S2A", "S2B"):
        t = xl.parse(f"Spectral Responses ({plat})")
        wl = t["SR_WL"].to_numpy(float)
        assert np.all(np.diff(wl) == 1.0), "expected a 1-nm table"
        fine = np.arange(wl[0], wl[-1] + 1e-9, 0.1)
        rows, info = [], {}
        for b in list(S2_GSD):
            r = t[f"{plat}_SR_AV_{b}"].to_numpy(float)
            r_fine = np.interp(fine, wl, r)
            cen = float(np.trapz(fine * np.clip(r_fine, 0, None), fine) / np.trapz(np.clip(r_fine, 0, None), fine))
            half = r_fine >= 0.5 * r_fine.max()
            info[b] = {"centroid_nm": round(cen, 3), "fwhm_range_nm": [round(float(fine[half][0]), 1), round(float(fine[half][-1]), 1)],
                       "coverage": round(ss.coverage_fraction(r_fine, fine, canon), 4),
                       "n_canonical_in_halfmax": int(np.sum((canon >= fine[half][0]) & (canon <= fine[half][-1]))),
                       "n_negative_table_values": int((r < 0).sum()),
                       "native_gsd_m": S2_GSD[b], "kept": b in S2_KEEP, "drop_reason": S2_DROP.get(b)}
            if b in S2_KEEP:
                rows.append(ss.weights_from_response(np.interp(canon, wl, r)))
        out[plat] = (np.vstack(rows), info)
    return out


def enmap_operator(canon):
    d = pd.read_csv(ENMAP_CSV)
    assert list(d.columns) == ["wavelength", "fwhm"] and len(d) == 224
    keep_rows, recs = [], []
    lo_c, hi_c = canon.min(), canon.max()
    for i, (c, fw) in enumerate(zip(d.wavelength.to_numpy(float), d.fwhm.to_numpy(float))):
        fine = np.arange(c - 5 * fw, c + 5 * fw, 0.05)
        cov = ss.coverage_fraction(ss.gaussian_srf(c, fw, fine), fine, canon)
        n_in = int(np.sum(np.abs(canon - c) <= fw / 2))
        reasons = []
        if cov < COVERAGE_MIN:
            where = [f"{a:.0f}-{b:.0f} nm window" for a, b in pp.DROP_WINDOWS_NM[1:] if a - 3 * fw <= c <= b + 3 * fw]
            if c - 3 * fw < lo_c or c + 3 * fw > hi_c:
                where.append(f"canonical range edge ({lo_c:.0f}-{hi_c:.0f} nm)")
            reasons.append(f"coverage {100 * cov:.1f}% < {100 * COVERAGE_MIN:.0f}% ({'; '.join(where) or 'gap'})")
        if n_in < MIN_CENTRES_IN_FWHM:
            reasons.append(f"{n_in} canonical centres within +-FWHM/2 (< {MIN_CENTRES_IN_FWHM})")
        rec = {"index_in_file": i, "centre_nm": float(c), "fwhm_nm": float(fw), "coverage": round(cov, 4),
               "n_canonical_in_fwhm": n_in, "effective_fwhm_nm": None, "kept": not reasons, "drop_reason": "; ".join(reasons) or None}
        recs.append(rec)
        if not reasons:
            keep_rows.append(ss.weights_from_response(ss.gaussian_srf(c, fw, canon)))
    return np.vstack(keep_rows), recs, d


def plot(s2w, s2names, enw, ennames, canon, path):
    fig, axes = plt.subplots(2, 1, figsize=(12, 6.5), sharex=True)
    for ax, W, names, title in [(axes[0], s2w, s2names, "Sentinel-2A MSI (10 bands) — weights on the 369 canonical bands"),
                                (axes[1], enw, ennames, f"EnMAP ({len(ennames)} bands kept; Gaussian SRFs, EnMAP-Box enmap.csv)")]:
        for k, row in enumerate(W):
            ax.plot(canon, row, lw=1.0 if len(W) < 20 else 0.6)
            if len(W) < 20:
                ax.annotate(names[k].split("_", 1)[1], (canon[np.argmax(row)], row.max()), fontsize=7, ha="center", va="bottom")
        for a, b in pp.DROP_WINDOWS_NM[1:]:
            ax.axvspan(a, b, color="#e6e5e0", lw=0, zorder=0)
        ax.set_title(title, fontsize=9, loc="left")
        ax.set_ylabel("weight", fontsize=8)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[-1].set_xlabel("Wavelength (nm)")
    fig.tight_layout()
    fig.savefig(path, dpi=180)


def main():
    for p in (OUT_S2, OUT_EN, OUT_S2.with_suffix(".json"), OUT_EN.with_suffix(".json")):
        if p.exists():
            raise FileExistsError(f"{p} exists; bump the version")
    canon = np.asarray(pp.load_canonical_wavelengths(), dtype=float)
    av = avng_fwhm(sys.argv[1])
    print(f"canonical bands: {len(canon)} ({canon[0]:.2f}-{canon[-1]:.2f} nm); AVIRIS-NG FWHM on canonical bands "
          f"min/median/max {av['fwhm_canonical_min']:.2f}/{av['fwhm_canonical_median']:.2f}/{av['fwhm_canonical_max']:.2f} nm "
          f"({len(av['cubes'])} test cubes, identical)")
    lim = [s.format(avng=f"{av['fwhm_canonical_min']:.2f}-{av['fwhm_canonical_max']:.2f}, median {av['fwhm_canonical_median']:.2f}") for s in LIMITATIONS]
    created = datetime.datetime.now().isoformat(timespec="seconds")

    # ── Sentinel-2 ──
    s2 = s2_operator(canon)
    WA, infoA = s2["S2A"]
    WB, infoB = s2["S2B"]
    names = [f"S2A_{b}" for b in S2_KEEP]
    print(f"\n== Sentinel-2 MSI: {S2_XLSX.name} (md5 {md5(S2_XLSX)})")
    print(f"{'band':5} {'GSD':>4} {'kept':>5} {'S2A centroid':>12} {'S2B centroid':>12} {'S2A half-max range':>19} "
          f"{'cov A':>6} {'n AVNG in half-max':>18}  drop reason")
    for b in S2_GSD:
        a, bb = infoA[b], infoB[b]
        print(f"{b:5} {a['native_gsd_m']:>4} {str(a['kept']):>5} {a['centroid_nm']:12.2f} {bb['centroid_nm']:12.2f} "
              f"{str(a['fwhm_range_nm']):>19} {100 * a['coverage']:5.1f}% {a['n_canonical_in_halfmax']:18d}  {a['drop_reason'] or ''}")
    print(f"weights: S2A {WA.shape}, rows sum 1 (max |sum-1| {np.abs(WA.sum(1) - 1).max():.1e}), min {WA.min():.1e}; "
          f"S2A vs S2B max |dW| {np.abs(WA - WB).max():.4f}")
    np.savez(OUT_S2, weights=WA, weights_s2b=WB, names=np.array(names), names_s2b=np.array([f"S2B_{b}" for b in S2_KEEP]),
             wavelengths=np.array([infoA[b]["centroid_nm"] for b in S2_KEEP]),
             wavelengths_s2b=np.array([infoB[b]["centroid_nm"] for b in S2_KEEP]), canonical_wavelengths=canon)
    meta_s2 = {
        "file": OUT_S2.name, "created": created, "script": "Pipeline_continuity_tests/Phase2/srf_weights_v01.py",
        "module": "common/spectral_sensor_v01.py", "module_version": ss.SS_VERSION,
        "sensor": "Sentinel-2 MSI", "platform_modelled": "S2A", "platform_check_only": "S2B (weights_s2b; S2A-S2B difference reported, not modelled)",
        "platform_note": "S2A and S2B were both in orbit during the AVIRIS-NG BioSCape flights (Oct-Nov 2023); S2C (launched Sept 2024) not used.",
        "source": {"title": "Sentinel-2 Spectral Response Functions", "document": "COPE-GSEG-EOPG-TN-15-0007", "version": "4.0",
                   "document_date": "2024-06-04", "page": "https://sentiwiki.copernicus.eu/web/s2-documents",
                   "file": C.rel(S2_XLSX), "md5": md5(S2_XLSX), "access_date": ACCESS_DATE,
                   "sheets": ["Spectral Responses (S2A)", "Spectral Responses (S2B)"],
                   "md5_note": "md5 equals the cb= query value of ESA's download link"},
        "weighting": "SRF (1-nm table, linear interpolation) at the 369 canonical centres, row-normalised to sum 1; negative table values set to 0",
        "bands_kept": S2_KEEP, "bands_dropped": S2_DROP, "bands": {"S2A": infoA, "S2B": infoB},
        "native_gsd_m": {b: S2_GSD[b] for b in S2_KEEP},
        "subsets": {"S2A_10m": ["S2A_B2", "S2A_B3", "S2A_B4", "S2A_B8"]},
        "phase3_pairing": {"S2A-MSI 10m (B2 B3 B4 B8)": "10 m (native GSD of all four bands)",
                           "S2A-MSI (10 bands)": "20 m (native GSD of B5 B6 B7 B8A B11 B12; the 10-m bands are aggregated to 20 m)"},
        "aviris_ng_fwhm": av, "limitations": lim, "canonical_bands": "common/canonical_bands_v03.json",
    }
    OUT_S2.with_suffix(".json").write_text(json.dumps(meta_s2, indent=1))

    # ── EnMAP ──
    WE, recs, d = enmap_operator(canon)
    for r in recs:
        r["effective_fwhm_nm"] = round(float(np.hypot(r["fwhm_nm"], av["fwhm_canonical_median"])), 2)
    kept = [r for r in recs if r["kept"]]
    en_names = [f"EnMAP_{r['centre_nm']:.2f}" for r in kept]
    assert len(set(en_names)) == len(en_names)
    print(f"\n== EnMAP: {C.rel(ENMAP_CSV)} (md5 {md5(ENMAP_CSV)}): {len(recs)} bands in file, "
          f"{len(kept)} kept, {len(recs) - len(kept)} dropped")
    print(f"first band in file {d.wavelength.iloc[0]} nm / FWHM {d.fwhm.iloc[0]}; EnMAP FAQ v2.8 example {FAQ_FIRST_BAND[0]} / "
          f"{FAQ_FIRST_BAND[1]}: centre difference {d.wavelength.iloc[0] - FAQ_FIRST_BAND[0]:+.3f} nm, FWHM difference "
          f"{d.fwhm.iloc[0] - FAQ_FIRST_BAND[1]:+.5f} nm")
    fk = np.array([r["fwhm_nm"] for r in kept])
    ek = np.array([r["effective_fwhm_nm"] for r in kept])
    print(f"kept: {kept[0]['centre_nm']:.2f}-{kept[-1]['centre_nm']:.2f} nm; FWHM {fk.min():.2f}-{fk.max():.2f} nm; "
          f"effective FWHM incl. AVIRIS-NG (sqrt(F^2 + {av['fwhm_canonical_median']:.2f}^2)) {ek.min():.2f}-{ek.max():.2f} nm; "
          f"min coverage kept {min(r['coverage'] for r in kept) * 100:.1f}%")
    print("dropped bands:")
    print(f"  {'#':>3} {'centre nm':>9} {'FWHM':>6} {'coverage':>8} {'n in FWHM':>9}  reason")
    for r in recs:
        if not r["kept"]:
            print(f"  {r['index_in_file']:3d} {r['centre_nm']:9.2f} {r['fwhm_nm']:6.2f} {100 * r['coverage']:7.1f}% "
                  f"{r['n_canonical_in_fwhm']:9d}  {r['drop_reason']}")
    print(f"weights: {WE.shape}, max |sum-1| {np.abs(WE.sum(1) - 1).max():.1e}")
    np.savez(OUT_EN, weights=WE, names=np.array(en_names), wavelengths=np.array([r["centre_nm"] for r in kept]),
             fwhm=fk, canonical_wavelengths=canon)
    meta_en = {
        "file": OUT_EN.name, "created": created, "script": "Pipeline_continuity_tests/Phase2/srf_weights_v01.py",
        "module": "common/spectral_sensor_v01.py", "module_version": ss.SS_VERSION, "sensor": "EnMAP HSI (VNIR + SWIR)",
        "source": {"provider": "EnMAP-Box (third party; not an EnMAP L2A METADATA.XML)", "repository": "https://github.com/EnMAP-Box/enmap-box",
                   "path": "enmapboxprocessing/algorithm/spectralresampling/enmap.csv",
                   "commit_fetched": "52e3c989725eaf73cf4739031a03d2e948c1b868 (main HEAD, 2026-09-02)",
                   "file_last_changed": "b77cf9ce36 (2023-09-14, 'resolved #579': new predefined-sensor file format)",
                   "values_origin": "EnMAP-Box issue #496 'update EnMAP sensor model' (opened 2023-06-06, closed 2023-06-27): "
                                    "'Use wavelength and fwhm from new EnMAP test image.'",
                   "file": C.rel(ENMAP_CSV), "md5": md5(ENMAP_CSV), "access_date": ACCESS_DATE,
                   "format": "224 rows (wavelength, fwhm) sorted by wavelength; VNIR / SWIR interleaved in the 902-993 nm overlap; "
                             "no detector column; no bands between 1759.8 and 1939.4 nm"},
        "provenance_check": {
            "post_2023_07_05_characterisation": "HYPOTHESIS: not confirmed, probably not",
            "basis": ["The values were set in EnMAP-Box issue #496 (closed 2023-06-27), i.e. before the 2023-07-05 change of "
                      "the SWIR band characterisation described in the EnMAP FAQ v2.8; the 2023-09-14 commit changed the file format.",
                      f"First band {d.wavelength.iloc[0]} nm / FWHM {d.fwhm.iloc[0]} vs the EnMAP FAQ v2.8 bandCharacterisation "
                      f"example {FAQ_FIRST_BAND[0]} nm / {FAQ_FIRST_BAND[1]}: centre difference "
                      f"{d.wavelength.iloc[0] - FAQ_FIRST_BAND[0]:+.3f} nm, FWHM identical."],
            "faq": "https://www.enmap.org/data/doc/EnMAP_FAQ.pdf (v2.8)"},
        "srf_model": "Gaussian, sigma = FWHM / (2 sqrt(2 ln 2)), evaluated at the 369 canonical centres, row-normalised to sum 1",
        "band_rule": {"coverage_min": COVERAGE_MIN, "min_canonical_centres_within_half_fwhm": MIN_CENTRES_IN_FWHM,
                      "coverage_definition": "share of the Gaussian SRF area (0.05-nm grid, +-5 FWHM) within half a band spacing "
                                             "of a canonical band centre", "overlap_bands": "VNIR/SWIR overlap bands kept, as delivered"},
        "n_bands_file": len(recs), "n_bands_kept": len(kept), "bands": recs,
        "native_gsd_m": 30, "phase3_pairing": {"EnMAP": "30 m"},
        "aviris_ng_fwhm": av, "limitations": lim + ["Band centres / FWHM from EnMAP-Box enmap.csv, not from an EnMAP L2A "
                                                    "METADATA.XML (bandCharacterisation); no per-scene or across-track (smile) variation."],
        "canonical_bands": "common/canonical_bands_v03.json",
    }
    OUT_EN.with_suffix(".json").write_text(json.dumps(meta_en, indent=1))
    plot(WA, names, WE, en_names, canon, C.path("work_dir") / "srf_weights_v01.png")
    print(f"\nwrote {OUT_S2.name} (md5 {md5(OUT_S2)}), {OUT_EN.name} (md5 {md5(OUT_EN)}), json files, srf_weights_v01.png")


if __name__ == "__main__":
    main()
