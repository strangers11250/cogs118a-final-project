"""Main experimental benchmark runner with inner Stratified CV and result file export.

Exports three plotting-ready files under results/:
  1. results/raw_trials.csv      - Per-trial train/val/test accuracy, F1, ROC-AUC, best_params, runtime
  2. results/cv_grid_results.csv - Full inner-CV hyperparameter sweep traces (powers 1D curves & 2D heatmaps)
  3. results/summary_metrics.csv - Trial-averaged (mean +/- std) metrics and per-split classifier rankings
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from threadpoolctl import threadpool_limits

from src.config import PROJECT_ROOT, load_all_configs, load_yaml
from src.data_loader import load_binary_dataset
from src.models import build_pipeline_and_grid
from src.preprocessing import build_preprocessor


def _format_partition_label(train_ratio: float) -> str:
    train_pct = int(round(train_ratio * 100))
    return f"{train_pct}/{100 - train_pct}"


def _compact_testing_grid(prefixed_grid: dict[str, list[Any]]) -> dict[str, list[Any]]:
    """Select a fast, rectangular sub-grid (up to 2 params x 3 values) when testing=True."""
    compact: dict[str, list[Any]] = {}
    for idx, (key, values) in enumerate(prefixed_grid.items()):
        if idx < 2 and len(values) > 3:
            indices = np.linspace(0, len(values) - 1, 3, dtype=int)
            compact[key] = [values[i] for i in indices]
        elif idx < 2:
            compact[key] = list(values)
        else:
            compact[key] = [values[0]]
    return compact


def _compute_continuous_scores(estimator: Any, X_eval: pd.DataFrame) -> np.ndarray | None:
    """Return continuous positive-class scores for ROC-AUC without requiring SVC(probability=True)."""
    if hasattr(estimator, "predict_proba"):
        proba = estimator.predict_proba(X_eval)
        return proba[:, 1] if proba.ndim == 2 and proba.shape[1] > 1 else proba.ravel()
    if hasattr(estimator, "decision_function"):
        return np.asarray(estimator.decision_function(X_eval)).ravel()
    return None


def _clean_param_dict(params: dict[str, Any]) -> dict[str, Any]:
    """Strip Pipeline step prefixes ('clf__', 'clf__estimator__') and convert tuples for JSON."""
    cleaned: dict[str, Any] = {}
    for k, v in params.items():
        short_k = k.replace("clf__estimator__", "").replace("clf__", "")
        if isinstance(v, tuple):
            v = list(v)
        elif isinstance(v, np.generic):
            v = v.item()
        cleaned[short_k] = v
    return cleaned


def _select_modal_params(grp: pd.DataFrame) -> tuple[str, str]:
    """Return (modal_best_params, param_agreement), breaking ties by highest score_val."""
    n_trials = len(grp)
    counts = grp["best_params"].value_counts()
    max_count = int(counts.iloc[0])
    tied = counts[counts == max_count].index.tolist()
    if len(tied) == 1:
        return str(tied[0]), f"{max_count}/{n_trials}"
    tied_rows = grp[grp["best_params"].isin(tied)].sort_values(
        by=["score_val", "score_test"], ascending=[False, False], kind="mergesort"
    )
    return str(tied_rows["best_params"].iloc[0]), f"{max_count}/{n_trials}*"


def build_summary_table(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate raw trial metrics into mean/std across seeds and compute classifier rankings."""
    group_cols = [
        "dataset",
        "dataset_display",
        "partition",
        "partition_label",
        "classifier",
        "classifier_display",
    ]
    agg_spec: dict[str, tuple[str, Any]] = {
        "n_trials": ("seed", "count"),
        "train_acc_mean": ("score_train", "mean"),
        "train_acc_std": ("score_train", "std"),
        "val_acc_mean": ("score_val", "mean"),
        "val_acc_std": ("score_val", "std"),
        "test_acc_mean": ("score_test", "mean"),
        "test_acc_std": ("score_test", "std"),
        "test_f1_mean": ("f1_test", "mean"),
        "test_f1_std": ("f1_test", "std"),
        "test_roc_auc_mean": ("roc_auc_test", "mean"),
        "test_roc_auc_std": ("roc_auc_test", "std"),
        "elapsed_sec_mean": ("elapsed_sec", "mean"),
    }
    if "fit_cv_sec" in raw_df.columns:
        agg_spec["fit_cv_sec_mean"] = ("fit_cv_sec", "mean")
    if "eval_sec" in raw_df.columns:
        agg_spec["eval_sec_mean"] = ("eval_sec", "mean")
    if "n_grid_configs" in raw_df.columns:
        agg_spec["n_grid_configs"] = ("n_grid_configs", "first")
    if "sec_per_config" in raw_df.columns:
        agg_spec["sec_per_config"] = ("sec_per_config", "mean")
    if "n_train_effective" in raw_df.columns:
        agg_spec["n_train_effective"] = ("n_train_effective", lambda s: int(round(float(s.mean()))))
    if "n_test_effective" in raw_df.columns:
        agg_spec["n_test_effective"] = ("n_test_effective", lambda s: int(round(float(s.mean()))))
    if "majority_baseline" in raw_df.columns:
        agg_spec["majority_baseline"] = ("majority_baseline", "mean")

    grouped = raw_df.groupby(group_cols, as_index=False, sort=False)
    agg_df = grouped.agg(**agg_spec)

    modal_params: list[str] = []
    agreements: list[str] = []
    for _, grp in raw_df.groupby(group_cols, sort=False):
        mp, agr = _select_modal_params(grp)
        modal_params.append(mp)
        agreements.append(agr)
    agg_df["modal_best_params"] = modal_params
    agg_df["param_agreement"] = agreements

    std_cols = [c for c in agg_df.columns if c.endswith("_std")]
    agg_df[std_cols] = agg_df[std_cols].fillna(0.0)

    # Rank classifiers within each (dataset, partition): 1.0 = highest mean test accuracy.
    # Round to 12 decimals first so IEEE-754 ~1e-16 noise never breaks exact ties.
    agg_df["rank_test"] = agg_df.groupby(["dataset", "partition"])["test_acc_mean"].transform(
        lambda s: s.round(12).rank(ascending=False, method="average")
    )
    return agg_df


def _balance_binary_dataset(
    X: pd.DataFrame,
    y: np.ndarray,
    max_samples: int | None,
    random_state: int,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Draw an exact 50/50 balanced subset of 0s and 1s (capped at max_samples total)."""
    rng = np.random.default_rng(random_state)
    idx_neg = np.flatnonzero(y == 0)
    idx_pos = np.flatnonzero(y == 1)
    per_class = min(len(idx_neg), len(idx_pos))
    if max_samples is not None:
        per_class = min(per_class, int(max_samples) // 2)
    sel_neg = rng.choice(idx_neg, size=per_class, replace=False)
    sel_pos = rng.choice(idx_pos, size=per_class, replace=False)
    sel = np.concatenate([sel_neg, sel_pos])
    rng.shuffle(sel)
    return X.iloc[sel].reset_index(drop=True), y[sel]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run COGS 118A nested CV benchmark.")
    parser.add_argument("--fresh", action="store_true", help="Ignore existing checkpoint CSVs and start fresh.")
    parser.add_argument("--datasets-config", type=str, default=None, help="Optional alternate datasets YAML path.")
    parser.add_argument("--results-dir", type=str, default=None, help="Optional output directory for result CSVs.")
    parser.add_argument("--balanced", action="store_true", help="Draw an exact 50/50 balanced subset of 0s and 1s.")
    parser.add_argument("--max-samples", type=int, default=None, help="Optional max total rows per dataset.")
    args, _ = parser.parse_known_args()

    env, experiment_cfg, hyperparams_cfg, datasets_cfg = load_all_configs()
    ds_cfg_rel = args.datasets_config or experiment_cfg.get("datasets_config")
    if ds_cfg_rel:
        ds_path = Path(ds_cfg_rel)
        if not ds_path.is_absolute():
            ds_path = PROJECT_ROOT / ds_path
        datasets_cfg = load_yaml(ds_path)

    res_cfg_rel = args.results_dir or experiment_cfg.get("results_dir")
    results_dir = Path(res_cfg_rel) if res_cfg_rel else env.results_dir
    if not results_dir.is_absolute():
        results_dir = PROJECT_ROOT / results_dir

    balanced_mode = bool(args.balanced or experiment_cfg.get("balance_classes", False))
    global_max_samples = args.max_samples if args.max_samples is not None else experiment_cfg.get("max_samples")

    testing_mode = bool(experiment_cfg.get("testing", False))
    cv_cfg = experiment_cfg.get("cross_validation", {})
    n_splits = 3 if testing_mode else int(cv_cfg.get("n_splits", 5))

    results_dir.mkdir(parents=True, exist_ok=True)
    raw_trials_path = results_dir / "raw_trials.csv"
    cv_grid_path = results_dir / "cv_grid_results.csv"
    summary_path = results_dir / "summary_metrics.csv"

    print(f"Loaded project: {experiment_cfg['project_name']}")
    print(f"Testing mode: {testing_mode} (inner CV folds={n_splits}) | Balanced 50/50: {balanced_mode} | Max samples: {global_max_samples}")
    print(f"Active classifiers ({len(experiment_cfg['active_classifiers'])}): {experiment_cfg['active_classifiers']}")
    print(f"Active datasets ({len(experiment_cfg['active_datasets'])}): {experiment_cfg['active_datasets']}")
    print(f"Partitions: {experiment_cfg['train_partitions']} | Seeds: {experiment_cfg['trial_seeds']}")
    print(f"Runtime N_JOBS={env.n_jobs} | Exporting to: {results_dir}")

    trial_rows: list[dict[str, Any]] = []
    cv_rows: list[dict[str, Any]] = []
    completed_keys: set[tuple[int, str, float, str]] = set()

    if not args.fresh and raw_trials_path.exists() and cv_grid_path.exists():
        prev_raw = pd.read_csv(raw_trials_path)
        if not prev_raw.empty and "testing_mode" in prev_raw.columns:
            if bool(prev_raw["testing_mode"].iloc[0]) == testing_mode:
                prev_cv = pd.read_csv(cv_grid_path)
                active_ds = set(experiment_cfg["active_datasets"])
                active_clf = set(experiment_cfg["active_classifiers"])
                active_seeds = set(experiment_cfg["trial_seeds"])
                active_parts = {round(float(p), 4) for p in experiment_cfg["train_partitions"]}

                prev_raw = prev_raw[
                    prev_raw["seed"].isin(active_seeds)
                    & prev_raw["dataset"].isin(active_ds)
                    & prev_raw["partition"].round(4).isin(active_parts)
                    & prev_raw["classifier"].isin(active_clf)
                ]
                prev_cv = prev_cv[
                    prev_cv["seed"].isin(active_seeds)
                    & prev_cv["dataset"].isin(active_ds)
                    & prev_cv["partition"].round(4).isin(active_parts)
                    & prev_cv["classifier"].isin(active_clf)
                ]
                trial_rows = prev_raw.to_dict(orient="records")
                cv_rows = prev_cv.to_dict(orient="records")
                completed_keys = {
                    (int(r["seed"]), str(r["dataset"]), round(float(r["partition"]), 4), str(r["classifier"]))
                    for r in trial_rows
                }
                if completed_keys:
                    print(f"Resuming from checkpoint: {len(completed_keys)} runs already completed.")

    with threadpool_limits(limits=1):
        for trial_idx, random_seed in enumerate(experiment_cfg["trial_seeds"], start=1):
            print(f"\n=== Trial {trial_idx}/{len(experiment_cfg['trial_seeds'])} (seed={random_seed}) ===")
            for dataset_key in experiment_cfg["active_datasets"]:
                dataset_cfg = datasets_cfg[dataset_key]
                dataset_display = dataset_cfg.get("display_name", dataset_key)
                X, y = load_binary_dataset(dataset_key, dataset_cfg, env.data_dir, random_state=random_seed)

                # Balance 50/50 if requested, or apply optional stratified max_samples cap
                max_samples = (
                    2500
                    if testing_mode
                    else (global_max_samples if global_max_samples is not None else dataset_cfg.get("max_samples"))
                )
                if balanced_mode:
                    X, y = _balance_binary_dataset(X, y, max_samples=max_samples, random_state=random_seed)
                elif max_samples and len(X) > int(max_samples):
                    X, _, y, _ = train_test_split(
                        X, y, train_size=int(max_samples), random_state=random_seed, stratify=y
                    )
                    X = X.reset_index(drop=True)

                preprocessor = build_preprocessor(X)
                pos_rate = float(np.mean(y))
                majority_baseline = float(max(pos_rate, 1.0 - pos_rate))

                for train_partition in experiment_cfg["train_partitions"]:
                    part_label = _format_partition_label(train_partition)
                    X_train, X_test, y_train, y_test = train_test_split(
                        X, y, train_size=train_partition, random_state=random_seed, stratify=y
                    )
                    inner_cv = StratifiedKFold(
                        n_splits=n_splits,
                        shuffle=bool(cv_cfg.get("shuffle", True)),
                        random_state=random_seed,
                    )

                    for classifier_key in experiment_cfg["active_classifiers"]:
                        run_key = (int(random_seed), dataset_key, round(float(train_partition), 4), classifier_key)
                        if run_key in completed_keys:
                            print(f"  [{dataset_key} | {part_label}] {classifier_key:19s} ... [cached checkpoint]")
                            continue

                        clf_cfg = hyperparams_cfg[classifier_key]
                        clf_display = clf_cfg.get("display_name", classifier_key)

                        X_train_fit, y_train_fit = X_train, y_train
                        clf_max_samples = clf_cfg.get("max_samples")
                        if not testing_mode and clf_max_samples and len(X_train_fit) > int(clf_max_samples):
                            X_train_fit, _, y_train_fit, _ = train_test_split(
                                X_train,
                                y_train,
                                train_size=int(clf_max_samples),
                                random_state=random_seed,
                                stratify=y_train,
                            )

                        n_train_effective = int(len(X_train_fit))
                        n_test_effective = int(len(X_test))

                        print(
                            f"  [{dataset_key} | {part_label} | n_tr={n_train_effective}] {classifier_key:19s} ...",
                            end=" ",
                            flush=True,
                        )

                        pipeline, prefixed_grid = build_pipeline_and_grid(
                            name=classifier_key,
                            clf_cfg=clf_cfg,
                            preprocessor=preprocessor,
                            random_state=random_seed,
                            n_jobs=1 if env.n_jobs != 1 else 1,
                        )
                        active_grid = (
                            _compact_testing_grid(prefixed_grid) if testing_mode else prefixed_grid
                        )

                        search = GridSearchCV(
                            estimator=pipeline,
                            param_grid=active_grid,
                            scoring="accuracy",
                            cv=inner_cv,
                            refit=True,
                            return_train_score=True,
                            n_jobs=env.n_jobs,
                            pre_dispatch="2*n_jobs",
                        )
                        t_fit0 = time.perf_counter()
                        search.fit(X_train_fit, y_train_fit)
                        fit_cv_sec = time.perf_counter() - t_fit0

                        t_eval0 = time.perf_counter()
                        best_est = search.best_estimator_
                        y_pred_train = best_est.predict(X_train_fit)
                        y_pred_test = best_est.predict(X_test)

                        score_train = float(accuracy_score(y_train_fit, y_pred_train))
                        score_val = float(search.best_score_)
                        score_test = float(accuracy_score(y_test, y_pred_test))
                        f1_tr = float(f1_score(y_train_fit, y_pred_train, zero_division=0))
                        f1_te = float(f1_score(y_test, y_pred_test, zero_division=0))

                        test_scores = _compute_continuous_scores(best_est, X_test)
                        roc_auc_te = (
                            float(roc_auc_score(y_test, test_scores))
                            if test_scores is not None and len(np.unique(y_test)) == 2
                            else float("nan")
                        )
                        eval_sec = time.perf_counter() - t_eval0

                        n_grid_configs = int(len(search.cv_results_["params"]))
                        sec_per_config = float(fit_cv_sec / max(n_grid_configs, 1))
                        elapsed = float(fit_cv_sec + eval_sec)

                        clean_best = _clean_param_dict(search.best_params_)
                        print(
                            f"train={score_train:.4f} val={score_val:.4f} "
                            f"test={score_test:.4f} f1={f1_te:.4f} "
                            f"(fit={fit_cv_sec:.2f}s, {sec_per_config:.3f}s/cfg)"
                        )

                        trial_rows.append(
                            {
                                "trial": trial_idx,
                                "seed": random_seed,
                                "dataset": dataset_key,
                                "dataset_display": dataset_display,
                                "partition": train_partition,
                                "partition_label": part_label,
                                "classifier": classifier_key,
                                "classifier_display": clf_display,
                                "n_train_effective": n_train_effective,
                                "n_test_effective": n_test_effective,
                                "majority_baseline": majority_baseline,
                                "score_train": score_train,
                                "score_val": score_val,
                                "score_test": score_test,
                                "f1_train": f1_tr,
                                "f1_test": f1_te,
                                "roc_auc_test": roc_auc_te,
                                "best_params": json.dumps(clean_best, sort_keys=True),
                                "fit_cv_sec": fit_cv_sec,
                                "eval_sec": eval_sec,
                                "n_grid_configs": n_grid_configs,
                                "sec_per_config": sec_per_config,
                                "elapsed_sec": elapsed,
                                "testing_mode": testing_mode,
                            }
                        )

                        cv_res = search.cv_results_
                        for idx_cfg, raw_params in enumerate(cv_res["params"]):
                            clean_p = _clean_param_dict(raw_params)
                            row: dict[str, Any] = {
                                "trial": trial_idx,
                                "seed": random_seed,
                                "dataset": dataset_key,
                                "dataset_display": dataset_display,
                                "partition": train_partition,
                                "partition_label": part_label,
                                "classifier": classifier_key,
                                "classifier_display": clf_display,
                                "params_json": json.dumps(clean_p, sort_keys=True),
                                "mean_train_score": float(cv_res["mean_train_score"][idx_cfg]),
                                "std_train_score": float(cv_res["std_train_score"][idx_cfg]),
                                "mean_val_score": float(cv_res["mean_test_score"][idx_cfg]),
                                "std_val_score": float(cv_res["std_test_score"][idx_cfg]),
                                "rank_val_score": int(cv_res["rank_test_score"][idx_cfg]),
                            }
                            for pk, pv in clean_p.items():
                                row[f"param_{pk}"] = json.dumps(pv) if isinstance(pv, list) else pv
                            cv_rows.append(row)

                        # Incremental checkpoint after every individual classifier
                        pd.DataFrame(trial_rows).to_csv(raw_trials_path, index=False)
                        pd.DataFrame(cv_rows).to_csv(cv_grid_path, index=False)

    raw_df = pd.DataFrame(trial_rows)
    cv_df = pd.DataFrame(cv_rows)
    summary_df = build_summary_table(raw_df)

    raw_df.to_csv(raw_trials_path, index=False)
    cv_df.to_csv(cv_grid_path, index=False)
    summary_df.to_csv(summary_path, index=False)

    print("\n=== Exported Result Files ===")
    print(f"  1. Raw trial results ({len(raw_df)} rows):     {raw_trials_path}")
    print(f"  2. Inner CV grid traces ({len(cv_df)} rows):  {cv_grid_path}")
    print(f"  3. Aggregated summary ({len(summary_df)} rows):    {summary_path}")


if __name__ == "__main__":
    main()
