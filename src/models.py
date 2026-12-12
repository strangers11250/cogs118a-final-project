"""Classifier factory and YAML hyperparameter grid builder."""

from __future__ import annotations

from typing import Any

from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from xgboost import XGBClassifier


def _normalize_mlp_layers(value: Any) -> Any:
    """Convert YAML lists like [128, 64, 32] into tuples required by MLPClassifier."""
    if isinstance(value, list):
        return tuple(value)
    return value


def instantiate_classifier(name: str, fixed_params: dict[str, Any], random_state: int, n_jobs: int) -> Any:
    """Instantiate a classifier family with fixed parameters from hyperparameters.yaml."""
    params = dict(fixed_params or {})
    if name == "mlp" and "hidden_layer_sizes" in params:
        params["hidden_layer_sizes"] = _normalize_mlp_layers(params["hidden_layer_sizes"])

    if name == "random_forest":
        return RandomForestClassifier(random_state=random_state, n_jobs=n_jobs, **params)
    if name == "xgboost":
        return XGBClassifier(random_state=random_state, n_jobs=n_jobs, **params)
    if name == "svm_rbf":
        # sklearn >= 1.9 deprecated SVC(probability=...); omit it unless calibrated probabilities are requested
        want_prob = bool(params.pop("probability", False))
        params.setdefault("kernel", "rbf")
        svc = SVC(random_state=random_state, **params)
        if want_prob:
            return CalibratedClassifierCV(svc, ensemble=False, cv=3)
        return svc
    if name == "mlp":
        return MLPClassifier(random_state=random_state, **params)
    if name == "knn":
        return KNeighborsClassifier(n_jobs=n_jobs, **params)
    if name == "logistic_regression":
        # sklearn >= 1.8 deprecated n_jobs and penalty on LogisticRegression (use l1_ratio instead)
        params.pop("n_jobs", None)
        if "penalty" in params and "l1_ratio" not in params:
            pen = params.pop("penalty")
            if pen == "l1":
                params["l1_ratio"] = 1.0
            elif pen == "l2":
                params["l1_ratio"] = 0.0
        return LogisticRegression(random_state=random_state, **params)

    raise ValueError(f"Unknown classifier key: {name!r}")


def build_pipeline_and_grid(
    name: str,
    clf_cfg: dict[str, Any],
    preprocessor: Any,
    random_state: int,
    n_jobs: int,
) -> tuple[Pipeline, dict[str, list[Any]]]:
    """Wrap preprocessor + classifier in a Pipeline and prefix YAML grid keys with 'clf__'."""
    clf = instantiate_classifier(
        name=name,
        fixed_params=clf_cfg.get("fixed_params", {}),
        random_state=random_state,
        n_jobs=n_jobs,
    )
    pipeline = Pipeline(steps=[("preprocess", preprocessor), ("clf", clf)])

    step_prefix = "clf__estimator__" if isinstance(clf, CalibratedClassifierCV) else "clf__"
    raw_grid: dict[str, list[Any]] = clf_cfg.get("param_grid", {})
    prefixed_grid: dict[str, list[Any]] = {}
    for param_name, values in raw_grid.items():
        if name == "mlp" and param_name == "hidden_layer_sizes":
            values = [_normalize_mlp_layers(v) for v in values]
        prefixed_grid[f"{step_prefix}{param_name}"] = list(values)

    return pipeline, prefixed_grid
