"""Smoke tests verifying YAML and .env configurations load, binarize targets, and instantiate models."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from pathlib import Path

from src.config import load_all_configs
from src.data_loader import _binarize_target
from src.models import build_pipeline_and_grid
from src.plot_results import generate_all_outputs
from src.preprocessing import build_preprocessor
from src.run_experiments import build_summary_table


def test_configs_and_model_instantiation() -> None:
    env, experiment_cfg, hyperparams_cfg, datasets_cfg = load_all_configs()

    assert experiment_cfg["train_partitions"] == [0.2, 0.5, 0.8]
    assert len(experiment_cfg["trial_seeds"]) >= 3

    dummy_X = pd.DataFrame(
        {
            "num_a": np.linspace(0.0, 10.0, 40),
            "cat_b": ["low", "high", "low", "mid"] * 10,
        }
    )
    dummy_y = np.array([0, 1] * 20)
    preprocessor = build_preprocessor(dummy_X)

    for clf_key in experiment_cfg["active_classifiers"]:
        assert clf_key in hyperparams_cfg
        clf_cfg = hyperparams_cfg[clf_key]
        pipeline, grid = build_pipeline_and_grid(
            name=clf_key,
            clf_cfg=clf_cfg,
            preprocessor=preprocessor,
            random_state=42,
            n_jobs=env.n_jobs,
        )
        assert "clf" in pipeline.named_steps
        assert len(grid) > 0

        # Ensure zero FutureWarnings during fit across all classifiers on scikit-learn 1.9+
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", FutureWarning)
            pipeline.fit(dummy_X, dummy_y)
            future_warnings = [w for w in caught if issubclass(w.category, FutureWarning)]
            assert not future_warnings, f"{clf_key} emitted FutureWarning: {future_warnings[0].message}"

    for ds_key in experiment_cfg["active_datasets"]:
        assert ds_key in datasets_cfg
        assert "uci_id" in datasets_cfg[ds_key]


def test_target_binarization_rules() -> None:
    # Adult trailing-period normalization
    s_adult = pd.Series(["<=50K", "<=50K.", ">50K", ">50K."])
    assert _binarize_target(s_adult, ">50K").tolist() == [0, 0, 1, 1]

    # Numeric threshold expressions (>15 and >7)
    s_grades = pd.Series([10, 15, 16, 19])
    assert _binarize_target(s_grades, ">15").tolist() == [0, 0, 1, 1]

    s_wine = pd.Series([5, 7, 8, 9])
    assert _binarize_target(s_wine, ">7").tolist() == [0, 0, 1, 1]


def test_export_and_plot_generation(tmp_path: Path) -> None:
    raw_rows = []
    cv_rows = []
    for seed in (42, 100):
        for part, plbl in ((0.2, "20/80"), (0.8, "80/20")):
            for clf, clbl, base in (("random_forest", "Random Forest", 0.86), ("svm_rbf", "SVM (RBF)", 0.84)):
                raw_rows.append(
                    {
                        "trial": 1,
                        "seed": seed,
                        "dataset": "adult",
                        "dataset_display": "Adult",
                        "partition": part,
                        "partition_label": plbl,
                        "classifier": clf,
                        "classifier_display": clbl,
                        "score_train": base + 0.05,
                        "score_val": base,
                        "score_test": base + 0.01 * part,
                        "f1_train": 0.75,
                        "f1_test": 0.72,
                        "roc_auc_test": 0.90,
                        "best_params": '{"C": 1.0}',
                        "elapsed_sec": 0.25,
                        "testing_mode": True,
                    }
                )
            for c_val in (0.1, 1.0, 10.0):
                for g_val in (0.01, 0.1):
                    cv_rows.append(
                        {
                            "trial": 1,
                            "seed": seed,
                            "dataset": "adult",
                            "dataset_display": "Adult",
                            "partition": part,
                            "partition_label": plbl,
                            "classifier": "svm_rbf",
                            "classifier_display": "SVM (RBF)",
                            "params_json": "{}",
                            "mean_train_score": 0.90,
                            "std_train_score": 0.01,
                            "mean_val_score": 0.84,
                            "std_val_score": 0.01,
                            "rank_val_score": 1,
                            "param_C": c_val,
                            "param_gamma": g_val,
                        }
                    )

    res_dir = tmp_path / "results"
    fig_dir = res_dir / "figures"
    res_dir.mkdir(parents=True)
    raw_df = pd.DataFrame(raw_rows)
    raw_df.to_csv(res_dir / "raw_trials.csv", index=False)
    pd.DataFrame(cv_rows).to_csv(res_dir / "cv_grid_results.csv", index=False)
    build_summary_table(raw_df).to_csv(res_dir / "summary_metrics.csv", index=False)

    generate_all_outputs(res_dir, [fig_dir])

    assert (fig_dir / "fig1_test_accuracy_heatmap.png").exists()
    assert (fig_dir / "fig2_partition_learning_curves.png").exists()
    assert (fig_dir / "fig3_classifier_rankings.png").exists()
    assert (fig_dir / "fig4_hyperparam_heatmaps.png").exists()
    assert (fig_dir / "fig5_bias_variance_curves.png").exists()
    assert (fig_dir / "fig6_accuracy_vs_runtime.png").exists()
    assert (res_dir / "tables" / "table_test_accuracy.tex").exists()
    assert (res_dir / "tables" / "table_train_val_test_appendix.tex").exists()

