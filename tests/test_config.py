"""Unit and smoke tests for configs, data integrity, model instantiation, summary stats, and plotting."""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import PROJECT_ROOT, load_all_configs, load_yaml
from src.data_loader import _binarize_target, load_binary_dataset, normalize_missing_tokens
from src.models import build_pipeline_and_grid
from src.plot_results import generate_all_outputs
from src.preprocessing import build_preprocessor
from src.run_experiments import build_summary_table


def test_configs_and_model_instantiation() -> None:
    env, experiment_cfg, hyperparams_cfg, datasets_cfg = load_all_configs()

    assert experiment_cfg["train_partitions"] == [0.2, 0.5, 0.8]
    assert len(experiment_cfg["trial_seeds"]) >= 3
    assert experiment_cfg["active_classifiers"] == [
        "random_forest",
        "xgboost",
        "svm_rbf",
        "knn",
        "logistic_regression",
    ]
    assert "mlp" not in experiment_cfg["active_classifiers"]
    assert experiment_cfg["active_datasets"] == ["adult", "student", "wine_quality", "spambase"]
    assert datasets_cfg["adult"]["max_samples"] == 5000
    assert "max_samples" not in hyperparams_cfg["svm_rbf"]

    balanced_ds = load_yaml(PROJECT_ROOT / "configs" / "datasets_balanced_5k.yaml")
    for ds_key in experiment_cfg["active_datasets"]:
        assert ds_key in datasets_cfg
        assert ds_key in balanced_ds
        assert "uci_id" in datasets_cfg[ds_key]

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

        # Ensure zero FutureWarnings during fit across all 5 classifiers on scikit-learn 1.9+
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", FutureWarning)
            pipeline.fit(dummy_X, dummy_y)
            future_warnings = [w for w in caught if issubclass(w.category, FutureWarning)]
            assert not future_warnings, f"{clf_key} emitted FutureWarning: {future_warnings[0].message}"


def test_target_binarization_rules() -> None:
    # Adult trailing-period normalization
    s_adult = pd.Series(["<=50K", "<=50K.", ">50K", ">50K."])
    assert _binarize_target(s_adult, ">50K").tolist() == [0, 0, 1, 1]

    # Numeric threshold expressions (>15 and >7)
    s_grades = pd.Series([10, 15, 16, 19])
    assert _binarize_target(s_grades, ">15").tolist() == [0, 0, 1, 1]

    s_wine = pd.Series([5, 7, 8, 9])
    assert _binarize_target(s_wine, ">7").tolist() == [0, 0, 1, 1]

    # Spambase binary string label "1"
    s_spam = pd.Series([0, 1, 0, 1])
    assert _binarize_target(s_spam, "1").tolist() == [0, 1, 0, 1]


def test_question_mark_normalization_and_deduplication(tmp_path: Path) -> None:
    df_in = pd.DataFrame(
        {
            "num": [1.0, 2.0, 2.0, 3.0, 4.0],
            "cat": ["a", "?", " ? ", np.nan, "b"],
        }
    )
    df_norm, n_q = normalize_missing_tokens(df_in)
    assert n_q == 2
    assert int(df_norm["cat"].isna().sum()) == 3

    # Write a synthetic raw parquet cache and verify load_binary_dataset normalizes '?' and deduplicates
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir(parents=True)
    to_cache = df_in.copy()
    to_cache["__raw_target__"] = [0, 1, 1, 0, 1]
    to_cache.to_parquet(raw_dir / "synthetic_raw.parquet", index=False)

    X_dedup, y_dedup = load_binary_dataset(
        "synthetic",
        {"uci_id": 999999, "positive_class": "1"},
        tmp_path,
        deduplicate=True,
    )
    # Rows 1 and 2 are identical after '?' -> NaN normalization, so 5 -> 4 unique rows
    assert len(X_dedup) == 4
    assert len(y_dedup) == 4
    assert int(X_dedup["cat"].isna().sum()) == 2
    # Encoded columns should be num (1) + cat in {'a', 'b'} (2) = 3, with NO '?' dummy column
    Xt = build_preprocessor(X_dedup).fit_transform(X_dedup)
    assert Xt.shape == (4, 3)

    X_raw, y_raw = load_binary_dataset(
        "synthetic",
        {"uci_id": 999999, "positive_class": "1"},
        tmp_path,
        deduplicate=False,
    )
    assert len(X_raw) == 5
    assert len(y_raw) == 5

    # Verify real cached datasets if present on disk
    real_data_dir = PROJECT_ROOT / "data"
    if (real_data_dir / "raw" / "adult_raw.parquet").exists():
        X_adult, _ = load_binary_dataset(
            "adult",
            {"uci_id": 2, "target_column": "income", "positive_class": ">50K"},
            real_data_dir,
            deduplicate=False,
        )
        assert int(X_adult.isna().sum().sum()) == 6465
        Xt_adult = build_preprocessor(X_adult).fit_transform(X_adult)
        assert Xt_adult.shape[1] == 105

    if (real_data_dir / "raw" / "wine_quality_raw.parquet").exists():
        X_wine, y_wine = load_binary_dataset(
            "wine_quality",
            {"uci_id": 186, "target_column": "quality", "positive_class": ">=7"},
            real_data_dir,
            deduplicate=True,
        )
        assert len(X_wine) == 5318
        assert len(y_wine) == 5318
        assert int(X_wine.duplicated().sum()) == 0


def test_summary_rank_tie_rounding_and_modal_params() -> None:
    # Construct two classifiers whose 3-seed test means differ only by IEEE-754 ~1.11e-16 noise
    val_a = 257.0 / 363.0
    val_b = val_a + 1.11e-16
    rows = []
    # Classifier A: all 3 seeds disagree (1/3*), highest score_val is on seed=100 ("{"C": 10.0}")
    a_params = ['{"C": 0.1}', '{"C": 10.0}', '{"C": 1.0}']
    a_vals = [0.81, 0.85, 0.83]
    # Classifier B: 2/3 agree on '{"C": 1.0}'
    b_params = ['{"C": 1.0}', '{"C": 1.0}', '{"C": 0.1}']
    b_vals = [0.80, 0.82, 0.84]
    # Classifier C: 3/3 agree on '{"C": 5.0}', strictly lower test_acc
    for i, seed in enumerate((42, 100, 2026)):
        rows.append(
            {
                "trial": i + 1,
                "seed": seed,
                "dataset": "student",
                "dataset_display": "Student Performance",
                "partition": 0.8,
                "partition_label": "80/20",
                "classifier": "clf_a",
                "classifier_display": "Clf A",
                "n_train_effective": 400,
                "n_test_effective": 100,
                "majority_baseline": 0.55,
                "score_train": 0.95,
                "score_val": a_vals[i],
                "score_test": val_a,
                "f1_train": 0.90,
                "f1_test": 0.70,
                "roc_auc_test": 0.80,
                "best_params": a_params[i],
                "fit_cv_sec": 2.0,
                "eval_sec": 0.1,
                "n_grid_configs": 10,
                "sec_per_config": 0.2,
                "elapsed_sec": 2.1,
                "testing_mode": False,
            }
        )
        rows.append(
            {
                "trial": i + 1,
                "seed": seed,
                "dataset": "student",
                "dataset_display": "Student Performance",
                "partition": 0.8,
                "partition_label": "80/20",
                "classifier": "clf_b",
                "classifier_display": "Clf B",
                "n_train_effective": 400,
                "n_test_effective": 100,
                "majority_baseline": 0.55,
                "score_train": 0.95,
                "score_val": b_vals[i],
                "score_test": val_b,
                "f1_train": 0.90,
                "f1_test": 0.70,
                "roc_auc_test": 0.80,
                "best_params": b_params[i],
                "fit_cv_sec": 4.0,
                "eval_sec": 0.2,
                "n_grid_configs": 20,
                "sec_per_config": 0.2,
                "elapsed_sec": 4.2,
                "testing_mode": False,
            }
        )
        rows.append(
            {
                "trial": i + 1,
                "seed": seed,
                "dataset": "student",
                "dataset_display": "Student Performance",
                "partition": 0.8,
                "partition_label": "80/20",
                "classifier": "clf_c",
                "classifier_display": "Clf C",
                "n_train_effective": 400,
                "n_test_effective": 100,
                "majority_baseline": 0.55,
                "score_train": 0.90,
                "score_val": 0.75,
                "score_test": 0.60,
                "f1_train": 0.80,
                "f1_test": 0.60,
                "roc_auc_test": 0.70,
                "best_params": '{"C": 5.0}',
                "fit_cv_sec": 1.0,
                "eval_sec": 0.05,
                "n_grid_configs": 5,
                "sec_per_config": 0.2,
                "elapsed_sec": 1.05,
                "testing_mode": False,
            }
        )

    summary = build_summary_table(pd.DataFrame(rows)).set_index("classifier")
    # Clf A and Clf B must tie at rank 1.5 despite 1.11e-16 float difference
    assert summary.loc["clf_a", "rank_test"] == 1.5
    assert summary.loc["clf_b", "rank_test"] == 1.5
    assert summary.loc["clf_c", "rank_test"] == 3.0

    # Modal best params & agreement
    assert summary.loc["clf_a", "param_agreement"] == "1/3*"
    assert summary.loc["clf_a", "modal_best_params"] == '{"C": 10.0}'
    assert summary.loc["clf_b", "param_agreement"] == "2/3"
    assert summary.loc["clf_b", "modal_best_params"] == '{"C": 1.0}'
    assert summary.loc["clf_c", "param_agreement"] == "3/3"
    assert summary.loc["clf_c", "modal_best_params"] == '{"C": 5.0}'

    # New metadata & timing columns
    assert summary.loc["clf_a", "n_train_effective"] == 400
    assert summary.loc["clf_a", "n_test_effective"] == 100
    assert np.isclose(summary.loc["clf_a", "majority_baseline"], 0.55)
    assert np.isclose(summary.loc["clf_a", "fit_cv_sec_mean"], 2.0)
    assert np.isclose(summary.loc["clf_a", "sec_per_config"], 0.2)
    assert int(summary.loc["clf_a", "n_grid_configs"]) == 10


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
                        "n_train_effective": int(1000 * part),
                        "n_test_effective": int(1000 * (1 - part)),
                        "majority_baseline": 0.76,
                        "score_train": base + 0.05,
                        "score_val": base,
                        "score_test": base + 0.01 * part,
                        "f1_train": 0.75,
                        "f1_test": 0.72,
                        "roc_auc_test": 0.90,
                        "best_params": '{"C": 1.0}',
                        "fit_cv_sec": 0.20,
                        "eval_sec": 0.05,
                        "n_grid_configs": 6,
                        "sec_per_config": 0.20 / 6.0,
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
