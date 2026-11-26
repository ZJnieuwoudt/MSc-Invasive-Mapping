"""Phase 2d step 1, v02: EnMAP operator with the coverage-only band rule (user decision 2026-11-18).
    python -I srf_weights_v02.py <test cube folder>        (base_geo)

Why v02: srf_weights_v01's second EnMAP rule (>= 2 canonical centres within +-FWHM/2) removed 58 bands with
99.8-100 % SRF coverage, because EnMAP's FWHM (5.8-9 nm in those bands) is about the AVIRIS-NG band spacing (5 nm).
It was dropped BEFORE any model result existed. v02 keeps a band iff >= 90 % of its SRF area lies in canonical
coverage. The narrow-band undersampling is reported as a limitation instead (numbers below).
Sentinel-2 is unchanged: common/srf_s2_v01.* stays canonical. srf_enmap_v01.* is kept as audit evidence.
Writes common/srf_enmap_v02.{npz,json}, srf_weights_v02_enmap.png. Refuses to overwrite.
"""
import datetime
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import srf_weights_v01 as v01  # noqa: E402  (constants + helpers; its main() is not run)
from srf_weights_v01 import REPO, pp, ss, md5  # noqa: E402

OUT_EN = REPO / "common" / "srf_enmap_v02.npz"


def main():
    for p in (OUT_EN, OUT_EN.with_suffix(".json")):
        if p.exists():
            raise FileExistsError(p)
    canon = np.asarray(pp.load_canonical_wavelengths(), dtype=float)
    av = v01.avng_fwhm(sys.argv[1])
    d = pd.read_csv(v01.ENMAP_CSV)
    assert list(d.columns) == ["wavelength", "fwhm"] and len(d) == 224
    recs, rows = [], []
    for i, (c, fw) in enumerate(zip(d.wavelength.to_numpy(float), d.fwhm.to_numpy(float))):
        fine = np.arange(c - 5 * fw, c + 5 * fw, 0.05)
        cov = ss.coverage_fraction(ss.gaussian_srf(c, fw, fine), fine, canon)
        n_in = int(np.sum(np.abs(canon - c) <= fw / 2))
        reason = None
        if cov < v01.COVERAGE_MIN:
            where = [f"{a:.0f}-{b:.0f} nm window" for a, b in pp.DROP_WINDOWS_NM[1:] if a - 3 * fw <= c <= b + 3 * fw]
            reason = f"coverage {100 * cov:.1f}% < {100 * v01.COVERAGE_MIN:.0f}% ({'; '.join(where) or 'canonical range edge'})"
        w = ss.weights_from_response(ss.gaussian_srf(c, fw, canon))
        recs.append({"index_in_file": i, "centre_nm": float(c), "fwhm_nm": float(fw), "coverage": round(cov, 4),
                     "n_canonical_in_fwhm": n_in, "max_weight": round(float(w.max()), 4),
                     "nearest_canonical_nm": round(float(canon[np.argmax(w)]), 2),
                     "effective_fwhm_nm": round(float(np.hypot(fw, av["fwhm_canonical_median"])), 2),
                     "kept": reason is None, "drop_reason": reason})
        if reason is None:
            rows.append(w)
    W = np.vstack(rows)
    kept = [r for r in recs if r["kept"]]
    names = [f"EnMAP_{r['centre_nm']:.2f}" for r in kept]
    assert len(set(names)) == len(names)
    narrow = [r for r in kept if r["n_canonical_in_fwhm"] < 2]
    other = [r for r in kept if r["n_canonical_in_fwhm"] >= 2]
    eff = np.array([r["effective_fwhm_nm"] for r in kept])
    fk = np.array([r["fwhm_nm"] for r in kept])
    adj = np.array([W[i] @ W[i + 1] / np.linalg.norm(W[i]) / np.linalg.norm(W[i + 1]) for i in range(len(W) - 1)])
    near_dupes = [(names[i], names[i + 1], round(float(adj[i]), 3)) for i in np.flatnonzero(adj > 0.95)]

    print(f"EnMAP (v02, coverage >= {100 * v01.COVERAGE_MIN:.0f}% only): {v01.ENMAP_CSV.name} md5 {md5(v01.ENMAP_CSV)}; "
          f"{len(recs)} bands in file, {len(kept)} kept, {len(recs) - len(kept)} dropped")
    print(f"first band in file {d.wavelength.iloc[0]} nm / FWHM {d.fwhm.iloc[0]}; EnMAP FAQ v2.8 example "
          f"{v01.FAQ_FIRST_BAND[0]} / {v01.FAQ_FIRST_BAND[1]}: centre {d.wavelength.iloc[0] - v01.FAQ_FIRST_BAND[0]:+.3f} nm, "
          f"FWHM {d.fwhm.iloc[0] - v01.FAQ_FIRST_BAND[1]:+.5f} nm")
    print(f"kept range {kept[0]['centre_nm']:.2f}-{kept[-1]['centre_nm']:.2f} nm; FWHM {fk.min():.2f}-{fk.max():.2f} nm; "
          f"effective FWHM sqrt(F^2 + {av['fwhm_canonical_median']:.2f}^2) {eff.min():.2f}-{eff.max():.2f} nm; "
          f"min coverage kept {100 * min(r['coverage'] for r in kept):.1f}%")
    print(f"narrow-band limitation: {len(narrow)} kept bands have < 2 canonical centres within +-FWHM/2; their largest "
          f"single weight (nearest AVIRIS-NG band) {min(r['max_weight'] for r in narrow):.2f}-{max(r['max_weight'] for r in narrow):.2f} "
          f"(median {np.median([r['max_weight'] for r in narrow]):.2f}); other kept bands median "
          f"{np.median([r['max_weight'] for r in other]):.2f}")
    print(f"adjacent weight rows with cosine > 0.95: {len(near_dupes)} {near_dupes}")
    print("dropped bands:")
    print(f"  {'#':>3} {'centre nm':>9} {'FWHM':>6} {'coverage':>8}  reason")
    for r in recs:
        if not r["kept"]:
            print(f"  {r['index_in_file']:3d} {r['centre_nm']:9.2f} {r['fwhm_nm']:6.2f} {100 * r['coverage']:7.1f}%  {r['drop_reason']}")
    print(f"weights {W.shape}, max |row sum - 1| {np.abs(W.sum(1) - 1).max():.1e}")

    np.savez(OUT_EN, weights=W, names=np.array(names), wavelengths=np.array([r["centre_nm"] for r in kept]), fwhm=fk,
             canonical_wavelengths=canon)
    m1 = json.loads((REPO / "common" / "srf_enmap_v01.json").read_text())
    meta = {k: m1[k] for k in ("sensor", "source", "provenance_check", "srf_model", "native_gsd_m", "phase3_pairing",
                               "aviris_ng_fwhm", "limitations", "canonical_bands")}
    meta["limitations"] = m1["limitations"] + [
        f"Narrow-band undersampling: {len(narrow)} of the {len(kept)} kept EnMAP bands have FWHM about the AVIRIS-NG band "
        f"spacing (< 2 canonical centres within +-FWHM/2); the nearest AVIRIS-NG band carries "
        f"{min(r['max_weight'] for r in narrow):.2f}-{max(r['max_weight'] for r in narrow):.2f} of their weight (other bands: "
        f"median {np.median([r['max_weight'] for r in other]):.2f}). Effective FWHM of the simulated bands "
        f"(EnMAP FWHM combined with AVIRIS-NG {av['fwhm_canonical_median']:.2f} nm) is {eff.min():.2f}-{eff.max():.2f} nm."]
    meta.update({
        "file": OUT_EN.name, "created": datetime.datetime.now().isoformat(timespec="seconds"),
        "script": "Pipeline_continuity_tests/Phase2/srf_weights_v02.py", "module": "common/spectral_sensor_v01.py",
        "module_version": ss.SS_VERSION, "supersedes": "srf_enmap_v01 (kept as audit evidence)",
        "band_rule": {"coverage_min": v01.COVERAGE_MIN, "coverage_definition": m1["band_rule"]["coverage_definition"],
                      "overlap_bands": "VNIR/SWIR overlap bands kept, as delivered",
                      "dropped_rule": "v01 also required >= 2 canonical centres within +-FWHM/2; dropped (user decision "
                                      "2026-11-18, before any model result existed) because it removed 58 bands with "
                                      "99.8-100 % coverage (EnMAP FWHM ~ AVIRIS-NG 5-nm band spacing)"},
        "n_bands_file": len(recs), "n_bands_kept": len(kept), "n_narrow_bands": len(narrow),
        "adjacent_rows_cosine_gt_0.95": near_dupes, "bands": recs,
    })
    OUT_EN.with_suffix(".json").write_text(json.dumps(meta, indent=1))
    s2 = np.load(REPO / "common" / "srf_s2_v01.npz")
    v01.plot(s2["weights"], [str(n) for n in s2["names"]], W, names, canon, v01.C.path("work_dir") / "srf_weights_v02.png")
    print(f"wrote {OUT_EN.name} (md5 {md5(OUT_EN)}), {OUT_EN.with_suffix('.json').name}, srf_weights_v02.png")


if __name__ == "__main__":
    main()
