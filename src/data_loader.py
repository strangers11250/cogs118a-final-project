"""UCI dataset fetcher, local cache manager, and binary label mapper."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from ucimlrepo import fetch_ucirepo


def load_binary_dataset(
    dataset_key: str,
    dataset_cfg: dict[str, Any],
    data_dir: Path,
    random_state: int = 42,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Fetch a UCI dataset (caching under data/raw) and map labels to binary {0, 1}."""
    raw_dir = data_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    cache_path = raw_dir / f"{dataset_key}.parquet"

    if cache_path.exists():
        df = pd.read_parquet(cache_path)
        y = df.pop("__binary_target__").to_numpy(dtype=int)
        X = df
    else:
        if "openml_name" in dataset_cfg and dataset_key == "madelon":
            bunch = fetch_openml(name=dataset_cfg["openml_name"], version=1, as_frame=True)
            X = bunch.data.copy()
            raw_target = bunch.target.astype(str).str.strip()
        else:
            uci_obj = fetch_ucirepo(id=int(dataset_cfg["uci_id"]))
            X = uci_obj.data.features.copy()
            targets_df = uci_obj.data.targets
            target_col = dataset_cfg.get("target_column")
            if target_col and target_col in targets_df.columns:
                raw_target = targets_df[target_col]
            else:
                raw_target = targets_df.iloc[:, 0]
            raw_target = raw_target.astype(str).str.strip()

        pos_set = {str(v).strip() for v in dataset_cfg["positive_labels"]}
        y = raw_target.isin(pos_set).astype(int).to_numpy()

        to_cache = X.copy()
        to_cache["__binary_target__"] = y
        to_cache.to_parquet(cache_path, index=False)

    max_sub = dataset_cfg.get("max_subsample")
    if max_sub and len(X) > int(max_sub):
        X, _, y, _ = train_test_split(
            X, y, train_size=int(max_sub), stratify=y, random_state=random_state
        )
        X = X.reset_index(drop=True)

    return X, y
