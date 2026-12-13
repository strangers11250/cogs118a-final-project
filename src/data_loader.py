"""UCI dataset fetcher, local raw cache manager, and dynamic binary label mapper."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from ucimlrepo import fetch_ucirepo

_THRESHOLD_RE = re.compile(r"^(>=|<=|>|<|==)\s*([+-]?\d+(?:\.\d+)?)$")


def _extract_target_series(targets: pd.DataFrame | pd.Series, target_column: str | None) -> pd.Series:
    """Extract a 1D target Series from ucimlrepo targets."""
    if isinstance(targets, pd.Series):
        return targets
    if target_column and target_column in targets.columns:
        return targets[target_column]
    return targets.iloc[:, -1]


def _binarize_target(series: pd.Series, positive_rule: Any) -> np.ndarray:
    """Convert raw target Series to a 1D binary {0, 1} numpy array.

    Supports:
    - Numeric threshold strings like '>15', '>=10', '>=6', '<=5', '==1'
    - Lists/sets of positive labels like ['>50K', '>50K.']
    - String/scalar labels like '>50K' (ignores whitespace and trailing periods)
    """
    if positive_rule is None:
        arr = series.to_numpy().ravel().astype(int)
    elif isinstance(positive_rule, (list, tuple, set)):
        norm_pos = {str(v).strip().rstrip(".") for v in positive_rule}
        norm_s = series.astype(str).str.strip().str.rstrip(".")
        arr = norm_s.isin(norm_pos).to_numpy(dtype=int)
    else:
        rule_str = str(positive_rule).strip()
        match = _THRESHOLD_RE.match(rule_str)
        num_s = pd.to_numeric(series, errors="coerce")
        if match and num_s.notna().all():
            op, val_str = match.groups()
            threshold = float(val_str)
            if op == ">":
                mask = num_s > threshold
            elif op == ">=":
                mask = num_s >= threshold
            elif op == "<":
                mask = num_s < threshold
            elif op == "<=":
                mask = num_s <= threshold
            else:
                mask = num_s == threshold
            arr = mask.to_numpy(dtype=int)
        else:
            clean_rule = rule_str.rstrip(".")
            norm_s = series.astype(str).str.strip().str.rstrip(".")
            arr = (norm_s == clean_rule).to_numpy(dtype=int)

    unique_classes = np.unique(arr)
    if len(unique_classes) < 2:
        sample_vals = series.astype(str).str.strip().unique()[:10].tolist()
        raise ValueError(
            f"Binary mapping with positive_class={positive_rule!r} produced a single class "
            f"{unique_classes.tolist()}. Sample raw target values: {sample_vals}"
        )
    return arr


def normalize_missing_tokens(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Replace literal '?' (including whitespace-padded '?') with np.nan across string/object columns."""
    out = df.copy()
    n_replaced = 0
    for col in out.select_dtypes(include=["object", "string", "category"]).columns:
        s = out[col]
        if isinstance(s.dtype, pd.CategoricalDtype):
            s = s.astype("object")
        mask = s.notna() & (s.astype(str).str.strip() == "?")
        count = int(mask.sum())
        if count > 0:
            s = s.copy()
            s.loc[mask] = np.nan
            out[col] = s
            n_replaced += count
    return out, n_replaced


def load_binary_dataset(
    dataset_key: str,
    dataset_cfg: dict[str, Any],
    data_dir: Path,
    random_state: int = 42,
    deduplicate: bool = True,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Fetch a UCI dataset (caching normalized raw table under data/raw), deduplicate, and binarize labels."""
    raw_dir = data_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    target_col = dataset_cfg.get("target_column")
    raw_cache_path = raw_dir / f"{dataset_key}_raw.parquet"

    built_cache = False
    if raw_cache_path.exists():
        cached = pd.read_parquet(raw_cache_path)
        raw_target = cached.pop("__raw_target__")
        X, n_q = normalize_missing_tokens(cached)
    else:
        uci_obj = fetch_ucirepo(id=int(dataset_cfg["uci_id"]))
        X, n_q = normalize_missing_tokens(uci_obj.data.features)
        raw_target = _extract_target_series(uci_obj.data.targets, target_col)
        to_cache = X.copy()
        to_cache["__raw_target__"] = raw_target.to_numpy()
        to_cache.to_parquet(raw_cache_path, index=False)
        built_cache = True

    raw_n = len(X)
    total_missing = int(X.isna().sum().sum())
    y = _binarize_target(pd.Series(raw_target), dataset_cfg.get("positive_class"))

    if deduplicate:
        keep_mask = ~X.duplicated(keep="first")
        X = X.loc[keep_mask].reset_index(drop=True)
        y = y[keep_mask.to_numpy()]

    if built_cache:
        print(
            f"  [data_loader] Built raw cache for '{dataset_key}': "
            f"raw_N={raw_n}, dedup_N={len(X)} (dropped {raw_n - len(X)} duplicates), "
            f"missing={total_missing} (normalized '?'={n_q})"
        )

    return X, y
