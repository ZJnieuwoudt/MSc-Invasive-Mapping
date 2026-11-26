"""Area-weighted spatial aggregation of cube pixels to coarser grids (Phase 3, v01).

Used by Phase_02/Prediction/classify_hypercube_v_1_1_0.py in both of its modes. numpy only at import, so it
works in base_geo (numpy 1.24, cube I/O) and BioScape_SK_202511 (numpy 2.0, models).

Method (user decision, Phase 3 plan): block averaging (Matheson & Dennison 2012) generalised to non-integer
size ratios. No PSF is simulated (limitation; cf. Inamdar et al. 2023).
  - The coarse grid has square cells of exactly `target` metres, anchored at the cube's OUTER top-left corner
    (x0, y0) = (easting[0] - dx/2, northing[0] + |dy|/2). It is recorded per cube.
  - Each fine pixel is weighted by its overlap area with the cell. Only VALID fine pixels (preprocessing status
    'ok') contribute: value = sum(w * x) / sum(w) over valid pixels.
  - valid_fraction = valid overlap area / cell area. The part of a cell outside the cube counts as invalid.
    The caller decides validity (valid_fraction >= MIN_VALID_FRACTION).
  - If the native pixel is not smaller than the target (an 11.5 m cube at 10 m), the grid is the native grid
    itself (`identity`): value = the native pixel, valid_fraction = 1 or 0. The caller flags these rows.

Determinism: a cell's value depends only on the fine pixels it overlaps and on global per-axis weight lists.
The sums are explicit sequential elementwise adds over a fixed, padded index list (no BLAS, no pairwise
reduction), so a cell computed from a small points-mode window and from a map-mode strip is bit-identical.
Invalid pixels enter through np.where(valid, x, 0.0), never by multiplication, so NaN / -9999 cannot leak in.
"""
import numpy as np

RESAMPLE_VERSION = "v01"
GRID_REGULAR_ATOL = 1e-3


def fine_grid(easting, northing):
    """Fine (native) grid geometry from pixel-centre coordinates (regular grid, northing descending)."""
    e = np.asarray(easting, dtype=np.float64)
    n = np.asarray(northing, dtype=np.float64)
    dx = (e[-1] - e[0]) / (len(e) - 1)
    dy = (n[-1] - n[0]) / (len(n) - 1)
    if not (np.allclose(np.diff(e), dx, atol=GRID_REGULAR_ATOL) and np.allclose(np.diff(n), dy, atol=GRID_REGULAR_ATOL)):
        raise ValueError("cube grid is not regular")
    if dx <= 0 or dy >= 0:
        raise ValueError(f"unexpected grid orientation dx={dx}, dy={dy}")
    return {"x0": float(e[0] - dx / 2), "y0": float(n[0] - dy / 2), "dx": float(dx), "dy": float(-dy),
            "nx": int(len(e)), "ny": int(len(n))}


def axis_weights(n_fine, pixel_size, target):
    """Per-axis overlap lists for cells of size `target` over `n_fine` pixels of size `pixel_size`.

    Returns (idx, w), both (n_cells, L): fine indices overlapping each cell and the overlap length in units of
    one fine pixel (0 < w <= 1). Rows are padded to a common length L with the cell's first index and weight 0.
    """
    k = target / pixel_size
    n_cells = int(np.ceil(n_fine / k - 1e-9))
    lists = []
    for j in range(n_cells):
        lo, hi = j * k, (j + 1) * k
        cs = np.arange(int(np.floor(lo)), min(int(np.ceil(hi)), n_fine))
        ov = np.minimum(cs + 1, hi) - np.maximum(cs, lo)
        keep = ov > 0
        lists.append((cs[keep], ov[keep]))
    L = max(len(c) for c, _ in lists)
    idx = np.empty((n_cells, L), dtype=np.int64)
    w = np.zeros((n_cells, L), dtype=np.float64)
    for j, (cs, ov) in enumerate(lists):
        idx[j, :] = cs[0]
        idx[j, :len(cs)] = cs
        w[j, :len(cs)] = ov
    return idx, w


class CoarseGrid:
    """Coarse grid of one cube at one target resolution (see module docstring)."""

    def __init__(self, fine, target):
        self.fine = dict(fine)
        self.target = float(target)
        self.identity = max(fine["dx"], fine["dy"]) >= self.target
        self.x0, self.y0 = fine["x0"], fine["y0"]
        if self.identity:
            self.cell_x, self.cell_y = fine["dx"], fine["dy"]
            self.row_idx = np.arange(fine["ny"], dtype=np.int64)[:, None]
            self.col_idx = np.arange(fine["nx"], dtype=np.int64)[:, None]
            self.row_w = np.ones((fine["ny"], 1))
            self.col_w = np.ones((fine["nx"], 1))
            self.area_norm = 1.0
        else:
            self.cell_x = self.cell_y = self.target
            self.row_idx, self.row_w = axis_weights(fine["ny"], fine["dy"], self.target)
            self.col_idx, self.col_w = axis_weights(fine["nx"], fine["dx"], self.target)
            self.area_norm = (self.target / fine["dy"]) * (self.target / fine["dx"])
        self.n_rows, self.n_cols = len(self.row_idx), len(self.col_idx)

    def cell_of(self, x, y):
        """(row, col, inside) of the cell containing each point (coordinates in the cube CRS)."""
        x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
        col = np.floor((x - self.x0) / self.cell_x).astype(np.int64)
        row = np.floor((self.y0 - y) / self.cell_y).astype(np.int64)
        inside = (col >= 0) & (col < self.n_cols) & (row >= 0) & (row < self.n_rows)
        return row, col, inside

    def fine_rows(self, rows):
        """(first, stop) fine-row range covering coarse rows `rows` (array-like of cell rows)."""
        r = self.row_idx[np.asarray(rows)]
        return int(r.min()), int(r.max()) + 1

    def fine_cols(self, cols):
        c = self.col_idx[np.asarray(cols)]
        return int(c.min()), int(c.max()) + 1

    def transform(self):
        """GDAL-style affine (a, b, c, d, e, f) of the coarse grid: x = c + a*col, y = f + e*row."""
        return (self.cell_x, 0.0, self.x0, 0.0, -self.cell_y, self.y0)

    def describe(self):
        return {"target_m": self.target, "identity_native_coarser": bool(self.identity),
                "origin_x": self.x0, "origin_y": self.y0, "cell_x": self.cell_x, "cell_y": self.cell_y,
                "n_rows": self.n_rows, "n_cols": self.n_cols,
                "max_fine_per_cell_axis": [int(self.row_idx.shape[1]), int(self.col_idx.shape[1])]}


def _two_pass(values, rows, cols, grid, r_off, c_off, binary=False):
    """sum over cells (rows x cols) of w_row * w_col * values, sequential fixed-order adds.

    values: (nr, nc) or (nr, nc, B) local block, fine rows r_off.. / cols c_off..; must cover the cells.
    binary: use weight 1 for every overlapping pixel instead of the overlap (pixel counts).
    """
    ri, rw = grid.row_idx[rows] - r_off, grid.row_w[rows]
    ci, cw = grid.col_idx[cols] - c_off, grid.col_w[cols]
    if binary:
        rw, cw = (rw > 0).astype(np.float64), (cw > 0).astype(np.float64)
    if ri.min() < 0 or ci.min() < 0 or ri.max() >= values.shape[0] or ci.max() >= values.shape[1]:
        raise ValueError("block does not cover the requested cells")
    extra = values.shape[2:]
    s1 = np.zeros((values.shape[0], len(cols)) + extra, dtype=np.float64)
    for t in range(ci.shape[1]):
        w = cw[:, t].reshape((1, -1) + (1,) * len(extra))
        s1 += values[:, ci[:, t]] * w
    out = np.zeros((len(rows), len(cols)) + extra, dtype=np.float64)
    for t in range(ri.shape[1]):
        w = rw[:, t].reshape((-1, 1) + (1,) * len(extra))
        out += s1[ri[:, t]] * w
    return out


def aggregate(X, valid, grid, rows, cols, r_off=0, c_off=0):
    """Area-weighted mean over valid fine pixels for cells rows x cols.

    X     : (nr, nc, B) float64 fine block (rows r_off.., cols c_off..)
    valid : (nr, nc) bool, True = status ok
    rows, cols : 1-D arrays of coarse cell indices (all combinations are computed)
    Returns (mean (len(rows), len(cols), B) with NaN where no valid area, valid_fraction (len(rows), len(cols))).
    """
    X = np.asarray(X, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    rows, cols = np.atleast_1d(rows), np.atleast_1d(cols)
    xz = np.where(valid[..., None], X, 0.0)
    num = _two_pass(xz, rows, cols, grid, r_off, c_off)
    den = _two_pass(valid.astype(np.float64), rows, cols, grid, r_off, c_off)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(den[..., None] > 0, num / den[..., None], np.nan)
    frac = den / grid.area_norm
    return mean, frac


def area_fraction(mask, grid, rows, cols, r_off=0, c_off=0):
    """Overlap-area fraction of each cell covered by fine pixels where `mask` is True."""
    return _two_pass(np.asarray(mask, dtype=np.float64), np.atleast_1d(rows), np.atleast_1d(cols),
                     grid, r_off, c_off) / grid.area_norm


def pixel_counts(mask, grid, rows, cols, r_off=0, c_off=0):
    """Number of fine pixels with mask True that overlap each cell (any overlap > 0)."""
    return np.rint(_two_pass(np.asarray(mask, dtype=np.float64), np.atleast_1d(rows), np.atleast_1d(cols),
                             grid, r_off, c_off, binary=True)).astype(np.int64)
