"""Feature-builder pieces for one-.predict() model Pipelines (Phase 2c, control_15; v01).

Every final model of control_15 is persisted as ONE sklearn Pipeline that takes canonical-band input
(n_rows, 369; common/preprocessing order):

    Pipeline([('ds', DSAverage(n) | 'passthrough'),          # spectral downsampling (DS×N variants)
              ('features', fitted transformer | ConcatFeatures | 'passthrough'),
              ('select', ColumnSelect(idx) | 'passthrough'),   # Top-N / Boruta columns
              ('rf', fitted RandomForestClassifier)])

The fitted pieces are the very objects the training path used, so Pipeline.predict_proba reproduces the run's
evaluation-row probabilities bit for bit (asserted in control_15 for every final model).

DSAverage repeats the arithmetic of the control notebooks' spectral_downsample_combine exactly (chunk-wise
.mean(axis=1) + column_stack; not a matrix product, which differs in the last bits).
ConcatFeatures.fit_transform returns hstack(part.fit_transform(X, y)) and .transform hstack(part.transform(X)),
the same calls build_representation makes for a single transformer (y is ignored by every part except LDA).

MNF (common/mnf.py) is a duck-typed class (fit / transform / get_params / set_params, no sklearn import). With
sklearn 1.5.2 it works unchanged inside Pipeline / ConcatFeatures, with clone() and with joblib (checked in
control_15); no adapter class is used.
"""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

FP_VERSION = "v01"


class DSAverage(TransformerMixin, BaseEstimator):
    """Average every n_combine adjacent bands; trailing bands that do not fill a group are dropped."""

    def __init__(self, n_combine=2):
        self.n_combine = n_combine

    def fit(self, X, y=None):
        self.n_features_in_ = np.asarray(X).shape[1]
        return self

    def transform(self, X):
        X_arr = np.asarray(X)
        n = int(self.n_combine)
        n_keep = (X_arr.shape[1] // n) * n
        X_arr = X_arr[:, :n_keep]
        chunks = [X_arr[:, i:i + n].mean(axis=1) for i in range(0, n_keep, n)]
        return np.column_stack(chunks)


class ColumnSelect(TransformerMixin, BaseEstimator):
    """Keep columns `indices` (in that order) of the feature matrix; `names` are informational."""

    def __init__(self, indices=None, names=None):
        self.indices = indices
        self.names = names

    def fit(self, X, y=None):
        self.n_features_in_ = np.asarray(X).shape[1]
        return self

    def transform(self, X):
        return np.asarray(X)[:, np.asarray(self.indices, dtype=int)]

    def get_feature_names_out(self, input_features=None):
        return np.array(self.names, dtype=object)


class ConcatFeatures(TransformerMixin, BaseEstimator):
    """Fit each (name, transformer) on the same rows and concatenate the outputs column-wise.

    parts : list of (name, transformer); output names = the part's get_feature_names_out() if it has one,
            else f'{name}_{k}' (k = 1..n components).
    """

    def __init__(self, parts=None):
        self.parts = parts

    def fit_transform(self, X, y=None):
        X = np.asarray(X)
        Zs, names, widths = [], [], []
        for name, t in self.parts:
            Z = t.fit_transform(X, y)
            Zs.append(Z)
            widths.append(Z.shape[1])
            names += self._names(name, t, Z.shape[1])
        self.feature_names_ = names
        self.part_widths_ = widths
        self.n_features_in_ = X.shape[1]
        return np.hstack(Zs)

    def fit(self, X, y=None):
        self.fit_transform(X, y)
        return self

    def transform(self, X):
        X = np.asarray(X)
        return np.hstack([t.transform(X) for _, t in self.parts])

    @staticmethod
    def _names(name, t, width):
        if hasattr(t, "get_feature_names_out") and getattr(t, "prefix", None):
            return list(t.get_feature_names_out())
        return [f"{name}_{k + 1}" for k in range(width)]

    def get_feature_names_out(self, input_features=None):
        return np.array(self.feature_names_, dtype=object)


def make_pipeline(rf, ds=None, features=None, select_idx=None, select_names=None, n_bands=369):
    """Assemble the one-.predict() Pipeline from FITTED pieces (no refit). ds: int or None."""
    from sklearn.pipeline import Pipeline
    steps = [("ds", DSAverage(ds).fit(np.zeros((1, n_bands))) if ds else "passthrough"),
             ("features", features if features is not None else "passthrough"),
             ("select", ColumnSelect(list(map(int, select_idx)), select_names)   # stateless; no fit needed
              if select_idx is not None else "passthrough"),
             ("rf", rf)]
    return Pipeline(steps)
