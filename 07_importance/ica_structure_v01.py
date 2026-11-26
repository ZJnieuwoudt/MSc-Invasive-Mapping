"""Phase 5 add-on to importance_v01: structure correlations + unmixing coefficients for ALL 30 ICA components of the
final-fit AB FE all transformer, and the ICA ranking by final-fit Gini (used for fig A2).

Why: importance_v01 ranked ICA components by mean Gini over 5 fits after Hungarian matching, but ICA components are
poorly matched across fits (median |r| 0.794, min 0.138; ica_matching.csv), so A2 (which shows final-fit components)
ranks them by final-fit Gini instead. importance_v01 stored curves only for its own top 4.

Writes a NEW folder <outputs_dir>/ica_structure_v01_<ts>/ (importance_v01 untouched).
Gate: for components present in importance_v01, values are identical.
Run in BioScape_SK_202511.
"""
import json
import sys
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import importance_v01 as I  # noqa: E402

IMP = I.OUT_ROOT / I.C.run("importance")


def main():
    out = I.OUT_ROOT / f"ica_structure_v01_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    out.mkdir(parents=True, exist_ok=False)
    rows, X, wl = I.load_rows()
    ica = dict(joblib.load(I.transformer_path("AB_FE_all", "final")).parts)["ICA"]
    S = ica.transform(X)
    Xc = X - X.mean(axis=0)
    Xs = Xc / np.linalg.norm(Xc, axis=0)
    Sc = S - S.mean(axis=0)
    R = Xs.T @ (Sc / np.linalg.norm(Sc, axis=0))
    sc, co = [], []
    for c in range(S.shape[1]):
        sgn = np.sign(R[np.argmax(np.abs(R[:, c])), c])
        sc.append(pd.DataFrame({"kind": "ICA", "fit": "final", "component": f"ICA_{c + 1}", "wavelength_nm": wl,
                                "r": R[:, c] * sgn}))
        co.append(pd.DataFrame({"kind": "ICA", "fit": "final", "component": f"ICA_{c + 1}", "wavelength_nm": wl,
                                "coef": ica.components_[c] * sgn}))
    sc, co = pd.concat(sc), pd.concat(co)
    old_sc = I.pd.read_csv(IMP / "structure_correlations.csv", float_precision="round_trip")
    old_co = I.pd.read_csv(IMP / "coefficients.csv", float_precision="round_trip")
    for name in old_sc[old_sc.kind == "ICA"].component.unique():
        a = sc[sc.component == name].r.values
        b = old_sc[(old_sc.kind == "ICA") & (old_sc.component == name)].r.values
        ca = co[co.component == name].coef.values
        cb = old_co[(old_co.kind == "ICA") & (old_co.component == name)].coef.values
        I.gate(f"{name}: identical to importance_v01", np.array_equal(a, b) and np.array_equal(ca, cb))
    fe = pd.read_csv(IMP / "fe_gini_per_fit.csv")
    rank = fe[(fe.fit == "final") & fe.feature.str.startswith("ICA_")].sort_values("gini", ascending=False)
    rank = rank.assign(rank_final_gini=np.arange(1, len(rank) + 1))[["feature", "gini", "rank_final_gini"]]
    sc.to_csv(out / "ica_structure_correlations.csv", index=False)
    co.to_csv(out / "ica_coefficients.csv", index=False)
    rank.to_csv(out / "ica_rank_final_gini.csv", index=False)
    meta = {"script": str(Path(__file__).name), "script_md5": I.md5(Path(__file__)), "importance_run": str(IMP),
            "top4_final_gini": list(rank.feature.iloc[:4]), "gates": I.GATES,
            "rows": "all 5,911 ok rows", "sign": "largest |r| positive"}
    (out / "run_metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    I.log(f"top-4 ICA by final-fit Gini: {meta['top4_final_gini']} -> {out}")


if __name__ == "__main__":
    main()
