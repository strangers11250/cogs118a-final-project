"""Smoke tests verifying YAML and .env configurations load and instantiate all classifiers."""

from __future__ import annotations

import pandas as pd

from src.config import load_all_configs
from src.models import build_pipeline_and_grid
from src.preprocessing import build_preprocessor


def test_configs_and_model_instantiation() -> None:
    env, experiment_cfg, hyperparams_cfg, datasets_cfg = load_all_configs()

    assert experiment_cfg["train_partitions"] == [0.2, 0.5, 0.8]
    assert len(experiment_cfg["trial_seeds"]) >= 3

    dummy_X = pd.DataFrame(
        {
            "num_a": [1.0, 2.5, 3.2, 4.1],
            "cat_b": ["low", "high", "low", "mid"],
        }
    )
    preprocessor = build_preprocessor(dummy_X)

    for clf_key in experiment_cfg["active_classifiers"]:
        assert clf_key in hyperparams_cfg["classifiers"]
        clf_cfg = hyperparams_cfg["classifiers"][clf_key]
        pipeline, grid = build_pipeline_and_grid(
            name=clf_key,
            clf_cfg=clf_cfg,
            preprocessor=preprocessor,
            random_state=42,
            n_jobs=env.n_jobs,
        )
        assert "clf" in pipeline.named_steps
        assert len(grid) > 0

    for ds_key in experiment_cfg["active_datasets"]:
        assert ds_key in datasets_cfg["datasets"]
        assert "uci_url" in datasets_cfg["datasets"][ds_key]
