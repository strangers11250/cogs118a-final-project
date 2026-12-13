"""Overfitting sanity-check script (syllabus requirement: verify models reach high train accuracy)."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from src.config import PROJECT_ROOT, load_all_configs, load_yaml
from src.data_loader import load_binary_dataset
from src.models import instantiate_classifier
from src.preprocessing import build_preprocessor


def run_sanity_check(
    results_dir: Path | None = None,
    datasets_config: str | None = None,
    n_samples: int = 100,
    min_train_acc: float = 0.90,
    random_state: int = 42,
) -> pd.DataFrame:
    """Fit each active classifier with high-capacity params on a small stratified slice of each dataset."""
    env, experiment_cfg, hyperparams_cfg, datasets_cfg = load_all_configs()

    ds_cfg_rel = datasets_config or experiment_cfg.get("datasets_config")
    if ds_cfg_rel:
        ds_path = Path(ds_cfg_rel)
        if not ds_path.is_absolute():
            ds_path = PROJECT_ROOT / ds_path
        datasets_cfg = load_yaml(ds_path)

    if results_dir is None:
        res_cfg_rel = experiment_cfg.get("results_dir")
        results_dir = Path(res_cfg_rel) if res_cfg_rel else env.results_dir
    if not results_dir.is_absolute():
        results_dir = PROJECT_ROOT / results_dir
    results_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    with threadpool_limits(limits=1):
        for ds_key in experiment_cfg["active_datasets"]:
            ds_cfg = datasets_cfg[ds_key]
            ds_display = ds_cfg.get("display_name", ds_key)
            X, y = load_binary_dataset(ds_key, ds_cfg, env.data_dir, random_state=random_state)

            if len(X) > n_samples:
                X_sub, _, y_sub, _ = train_test_split(
                    X, y, train_size=n_samples, random_state=random_state, stratify=y
                )
                X_sub = X_sub.reset_index(drop=True)
            else:
                X_sub, y_sub = X.reset_index(drop=True), y

            preprocessor = build_preprocessor(X_sub)

            for clf_key in experiment_cfg["active_classifiers"]:
                clf_cfg = hyperparams_cfg[clf_key]
                clf_display = clf_cfg.get("display_name", clf_key)
                merged_params = dict(clf_cfg.get("fixed_params", {}) or {})
                overfit_params = dict(clf_cfg.get("sanity_overfit_params", {}) or {})
                merged_params.update(overfit_params)

                clf = instantiate_classifier(
                    name=clf_key,
                    fixed_params=merged_params,
                    random_state=random_state,
                    n_jobs=1,
                )
                pipe = Pipeline(steps=[("preprocess", preprocessor), ("clf", clf)])

                t0 = time.perf_counter()
                pipe.fit(X_sub, y_sub)
                fit_sec = time.perf_counter() - t0
                train_acc = float(accuracy_score(y_sub, pipe.predict(X_sub)))
                passed = bool(train_acc >= min_train_acc)

                rows.append(
                    {
                        "dataset": ds_key,
                        "dataset_display": ds_display,
                        "classifier": clf_key,
                        "classifier_display": clf_display,
                        "n_samples": int(len(X_sub)),
                        "train_acc": train_acc,
                        "min_threshold": float(min_train_acc),
                        "passed": passed,
                        "fit_sec": fit_sec,
                        "overfit_params": json.dumps(overfit_params, sort_keys=True),
                    }
                )

    df = pd.DataFrame(rows)
    out_path = results_dir / "sanity_check.csv"
    df.to_csv(out_path, index=False)

    print(f"\n=== Overfitting Sanity Check (n={n_samples}, threshold >= {min_train_acc:.2f}) ===")
    print(f"{'Dataset':<22s} {'Classifier':<24s} {'Train Acc':>10s} {'Fit (s)':>8s} {'Status':>8s}")
    print("-" * 76)
    for _, r in df.iterrows():
        status = "PASS" if r["passed"] else "FAIL"
        print(
            f"{r['dataset_display']:<22s} {r['classifier_display']:<24s} "
            f"{r['train_acc']:>10.4f} {r['fit_sec']:>8.3f} {status:>8s}"
        )
    print(f"\nSaved sanity check report to: {out_path}")

    failed = df[~df["passed"]]
    if not failed.empty:
        summary = ", ".join(
            f"{r['dataset']}/{r['classifier']}={r['train_acc']:.4f}" for _, r in failed.iterrows()
        )
        raise AssertionError(
            f"Overfitting sanity check failed (threshold >= {min_train_acc:.2f}): {summary}"
        )

    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Run overfitting sanity check across active datasets & classifiers.")
    parser.add_argument("--results-dir", type=str, default=None, help="Output directory for sanity_check.csv.")
    parser.add_argument("--datasets-config", type=str, default=None, help="Optional alternate datasets YAML path.")
    parser.add_argument("--n-samples", type=int, default=100, help="Stratified subset size per dataset (default: 100).")
    parser.add_argument("--min-acc", type=float, default=0.90, help="Minimum required training accuracy (default: 0.90).")
    args = parser.parse_args()

    res_dir = Path(args.results_dir) if args.results_dir else None
    run_sanity_check(
        results_dir=res_dir,
        datasets_config=args.datasets_config,
        n_samples=args.n_samples,
        min_train_acc=args.min_acc,
    )


if __name__ == "__main__":
    main()
