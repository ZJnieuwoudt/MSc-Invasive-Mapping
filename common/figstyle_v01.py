"""Thesis figure style (Phase 5, v01) — the ONE place class colours, fonts, sizes and wavelength-axis furniture
are defined. Every thesis figure script imports this module.

Class palette: Okabe & Ito (2008) colour-blind-safe set (agreed D1, Phase 5). Checked with a Machado et al. (2009)
CVD simulation in OKLab (ΔE×100, all 15 pairs): normal 15.6, protan 9.6, deutan 7.6 (IF–FB), tritan 8.5. The
deutan IF–FB pair is below the ΔE 8 target, so every class also has a fixed marker shape (secondary encoding),
used wherever classes are drawn as lines / points.

The Phase 3 GeoTIFFs (classify_hypercube_v_1_1_1.py CLASS_COLORS) keep their embedded colormap; map figures apply
this palette at render time, and write_qgis_qml() writes a QGIS style with the same colours.
"""
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

FIGSTYLE_VERSION = "v01"

# ── Classes ────────────────────────────────────────────────────────────────────────────────────────────────────────
CLASS_IDS = [0, 1, 2, 3, 4, 5]
CLASS_NAMES = {0: "Pinus", 1: "Eucalyptus", 2: "Acacia", 3: "Indigenous Forest", 4: "Fynbos", 5: "Renosterveld"}
CLASS_SHORT = {0: "P", 1: "E", 2: "A", 3: "IF", 4: "FB", 5: "RV"}
CLASS_COLORS = {0: "#0072B2", 1: "#56B4E9", 2: "#E69F00", 3: "#009E73", 4: "#CC79A7", 5: "#D55E00"}
CLASS_MARKERS = {0: "o", 1: "s", 2: "^", 3: "D", 4: "v", 5: "P"}
SHORT_TO_ID = {v: k for k, v in CLASS_SHORT.items()}
UNCLASSIFIED_VALUE, NODATA_VALUE = 6, 255            # as in classify_hypercube_v_1_1_1.py
UNCLASSIFIED_COLOR = "#BBBBBB"

# ── Neutral inks (text never wears a series colour) ────────────────────────────────────────────────────────────────
INK = "#1A1A1A"
INK_2 = "#555555"
INK_3 = "#8C8C8C"
GRID = "#E3E3E3"
WINDOW_GREY = "#D9D9D9"
SIG_BOTH = INK          # significant by McNemar AND bootstrap
SIG_MCN = INK_3         # McNemar only (hedged)

# ── Page sizes (A4 thesis) ─────────────────────────────────────────────────────────────────────────────────────────
CM = 1 / 2.54
SINGLE = 8 * CM       # single column
FULL = 16 * CM        # full text width

# ── Spectral furniture ─────────────────────────────────────────────────────────────────────────────────────────────
# Removed windows other than the < 412 nm end (common.preprocessing.DROP_WINDOWS_NM): water absorption.
WATER_WINDOWS_NM = [(1350.0, 1424.0), (1800.0, 1979.0)]
REGIONS_NM = [("VIS", 412, 680), ("RE", 680, 750), ("NIR", 750, 1350), ("SWIR1", 1424, 1800),
              ("SWIR2", 1979, 2501)]
WL_LIM = (400, 2510)
O2_FEATURES_NM = [763, 1269]
BLUE_END_NM = (412, 565)


def apply_style():
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "legend.fontsize": 7, "legend.title_fontsize": 7, "legend.frameon": False,
        "axes.linewidth": 0.6, "axes.edgecolor": INK_2, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK_2, "ytick.color": INK_2, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": False, "grid.color": GRID, "grid.linewidth": 0.5,
        "lines.linewidth": 1.0, "lines.markersize": 4, "errorbar.capsize": 0,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "savefig.dpi": 300, "figure.dpi": 150, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    })


def shade_windows(ax, label=False):
    for lo, hi in WATER_WINDOWS_NM:
        ax.axvspan(lo, hi, color=WINDOW_GREY, lw=0, zorder=0)
    if label:
        ylo, yhi = ax.get_ylim()
        for lo, hi in WATER_WINDOWS_NM:
            ax.text((lo + hi) / 2, ylo + 0.03 * (yhi - ylo), "H$_2$O", ha="center", va="bottom", fontsize=6,
                    color=INK_2, rotation=90)


def label_regions(ax, y=1.01, fontsize=6.5, lines=True):
    """Region names above the axes (axes-fraction y), faint dotted boundaries inside."""
    trans = ax.get_xaxis_transform()
    for name, lo, hi in REGIONS_NM:
        ax.text((lo + hi) / 2, y, name, transform=trans, ha="center", va="bottom", fontsize=fontsize, color=INK_2,
                clip_on=False)
        if lines:
            for x in (lo, hi):
                if x not in (412, 2501) and not any(abs(x - w) < 1 for ww in WATER_WINDOWS_NM for w in ww):
                    ax.axvline(x, color=INK_3, lw=0.4, ls=":", zorder=0.5)


def wavelength_axis(ax, xlabel=True, regions=True, windows=True):
    ax.set_xlim(*WL_LIM)
    ax.set_xticks([500, 750, 1000, 1250, 1500, 1750, 2000, 2250, 2500])
    if windows:
        shade_windows(ax)
    if regions:
        label_regions(ax)
    if xlabel:
        ax.set_xlabel("Wavelength (nm)")
    else:
        ax.tick_params(labelbottom=False)


def panel_label(ax, s, x=-0.02, y=1.0):
    ax.text(x, y, s, transform=ax.transAxes, ha="right", va="bottom", fontsize=9, fontweight="bold", color=INK)


def save_fig(fig, out_dir, fig_id, data, caption, sources, script):
    """Write <fig_id>.pdf (vector), .png (300 dpi), _data.csv (plotted values) and _caption.md."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {"Creator": f"{Path(script).name} (figstyle {FIGSTYLE_VERSION})"}
    fig.savefig(out_dir / f"{fig_id}.pdf", metadata=meta)
    fig.savefig(out_dir / f"{fig_id}.png", dpi=300)
    data.to_csv(out_dir / f"{fig_id}_data.csv", index=False)
    src = "\n".join(f"- `{s}`" for s in sources)
    (out_dir / f"{fig_id}_caption.md").write_text(
        f"# {fig_id}\n\n{caption}\n\n**Built by:** `{script}`\n\n**Sources (read-only):**\n{src}\n", encoding="utf-8")
    plt.close(fig)
    return out_dir / f"{fig_id}.png"


def write_qgis_qml(path):
    """QGIS paletted-raster style (.qml) with the thesis class palette for the v_1_1_x classified GeoTIFFs."""
    entries = [(k, CLASS_COLORS[k], CLASS_NAMES[k]) for k in CLASS_IDS] + \
              [(UNCLASSIFIED_VALUE, UNCLASSIFIED_COLOR, "Unclassified")]
    items = "\n".join(f'        <paletteEntry value="{v}" color="{c}" label="{n}" alpha="255"/>' for v, c, n in entries)
    qml = f"""<!DOCTYPE qgis PUBLIC 'http://mrcc.com/qgis.dtd' 'SYSTEM'>
<qgis version="3.28" styleCategories="AllStyleCategories">
  <pipe>
    <rasterrenderer type="paletted" band="1" opacity="1" alphaBand="-1" nodataColor="">
      <rasterTransparency/>
      <colorPalette>
{items}
      </colorPalette>
    </rasterrenderer>
  </pipe>
  <blendMode>0</blendMode>
</qgis>
"""
    Path(path).write_text(qml, encoding="utf-8")
    return path
