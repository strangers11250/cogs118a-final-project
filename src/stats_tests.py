"""Reproducible non-parametric and paired statistical tests for COGS 118A benchmarks.

Reads ``summary_metrics.csv`` and ``raw_trials.csv`` from a results directory and
exports all reported Friedman, Iman-Davenport, pairwise Wilcoxon (with Holm
adjustment), and partition-scaling paired t-tests to ``stats_tests.csv``.
"""

from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


def _iman_davenport(chi2_stat: float, n_blocks: int, k_models: int) -> tuple[float, float]:
    """Compute Iman-Davenport F-statistic and p-value from Friedman chi2."""
    denom = n_blocks * (k_models - 1) - chi2_stat
    if denom <= 0:
        return float("inf"), 0.0
    f_stat = ((n_blocks - 1) * chi2_stat) / denom
    df1 = k_models - 1
    df2 = (k_models - 1) * (n_blocks - 1)
    p_val = float(stats.f.sf(f_stat, df1, df2))
    return float(f_stat), p_val


def _holm_adjust(p_values: list[float]) -> list[float]:
    """Holm-Bonferroni step-down p-value adjustment."""
    m = len(p_values)
    order = np.argsort(p_values)
    adjusted = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * p_values[idx])
        running_max = max(running_max, val)
        adjusted[idx] = running_max
    return adjusted.tolist()


def run_stats_tests(results_dir: Path) -> pd.DataFrame:
    """Run all statistical tests for a results directory and export stats_tests.csv."""
    summary_path = results_dir / "summary_metrics.csv"
    raw_path = results_dir / "raw_trials.csv"
    summary = pd.read_csv(summary_path)
    raw = pd.read_csv(raw_path)

    rows: list[dict] = []
    classifiers = sorted(summary["classifier"].unique())
    k_models = len(classifiers)

    # 1. Conservative 4-dataset Friedman + Iman-Davenport (mean accuracy & mean rank)
    ds_acc = summary.pivot_table(
        index="dataset", columns="classifier", values="test_acc_mean", aggfunc="mean"
    )[classifiers]
    chi2_ds_acc, p_ds_acc = stats.friedmanchisquare(*[ds_acc[c].values for c in classifiers])
    f_ds_acc, pf_ds_acc = _iman_davenport(float(chi2_ds_acc), len(ds_acc), k_models)
    rows.append(
        {
            "family": "friedman_4ds_accuracy",
            "scope": "4_datasets_mean_accuracy",
            "comparison": "all_classifiers",
            "n_blocks": len(ds_acc),
            "statistic": float(chi2_ds_acc),
            "p_value": float(p_ds_acc),
            "p_holm": np.nan,
            "aux_stat": f_ds_acc,
            "aux_p": pf_ds_acc,
            "note": "Independent dataset-level Friedman on mean test accuracy; aux=Iman-Davenport F(4,12)",
        }
    )

    ds_rank = summary.pivot_table(
        index="dataset", columns="classifier", values="rank_test", aggfunc="mean"
    )[classifiers]
    chi2_ds_rank, p_ds_rank = stats.friedmanchisquare(*[ds_rank[c].values for c in classifiers])
    f_ds_rank, pf_ds_rank = _iman_davenport(float(chi2_ds_rank), len(ds_rank), k_models)
    rows.append(
        {
            "family": "friedman_4ds_rank",
            "scope": "4_datasets_mean_rank",
            "comparison": "all_classifiers",
            "n_blocks": len(ds_rank),
            "statistic": float(chi2_ds_rank),
            "p_value": float(p_ds_rank),
            "p_holm": np.nan,
            "aux_stat": f_ds_rank,
            "aux_p": pf_ds_rank,
            "note": "Independent dataset-level Friedman on mean ranks; aux=Iman-Davenport F(4,12)",
        }
    )

    # 2. Descriptive 12-cell (dataset x partition) & 36-trial Friedman tests
    cell_acc = summary.pivot_table(
        index=["dataset", "partition"], columns="classifier", values="test_acc_mean"
    )[classifiers]
    chi2_12, p_12 = stats.friedmanchisquare(*[cell_acc[c].values for c in classifiers])
    rows.append(
        {
            "family": "friedman_12cell_descriptive",
            "scope": "12_dataset_partition_cells",
            "comparison": "all_classifiers",
            "n_blocks": len(cell_acc),
            "statistic": float(chi2_12),
            "p_value": float(p_12),
            "p_holm": np.nan,
            "aux_stat": np.nan,
            "aux_p": np.nan,
            "note": "Descriptive (correlated partition blocks within datasets)",
        }
    )

    trial_acc = raw.pivot_table(
        index=["dataset", "partition", "seed"], columns="classifier", values="score_test"
    )[classifiers]
    chi2_36, p_36 = stats.friedmanchisquare(*[trial_acc[c].values for c in classifiers])
    rows.append(
        {
            "family": "friedman_36trial_descriptive",
            "scope": "36_trials",
            "comparison": "all_classifiers",
            "n_blocks": len(trial_acc),
            "statistic": float(chi2_36),
            "p_value": float(p_36),
            "p_holm": np.nan,
            "aux_stat": np.nan,
            "aux_p": np.nan,
            "note": "Descriptive (correlated partition x seed blocks)",
        }
    )

    # 3. Pairwise Wilcoxon signed-rank tests (12 cells & 36 trials) with Holm adjustment
    for label, pivot_df in [
        ("wilcoxon_12cell_descriptive", cell_acc),
        ("wilcoxon_36trial_descriptive", trial_acc),
    ]:
        pair_results = []
        for c1, c2 in combinations(classifiers, 2):
            stat, pval = stats.wilcoxon(pivot_df[c1].values, pivot_df[c2].values)
            pair_results.append((c1, c2, float(stat), float(pval)))
        holm_ps = _holm_adjust([r[3] for r in pair_results])
        for (c1, c2, stat, pval), p_holm in zip(pair_results, holm_ps):
            rows.append(
                {
                    "family": label,
                    "scope": f"{len(pivot_df)}_blocks",
                    "comparison": f"{c1}_vs_{c2}",
                    "n_blocks": len(pivot_df),
                    "statistic": stat,
                    "p_value": pval,
                    "p_holm": p_holm,
                    "aux_stat": float((pivot_df[c1] - pivot_df[c2]).mean()),
                    "aux_p": np.nan,
                    "note": "Descriptive paired Wilcoxon; aux_stat=mean accuracy diff (c1 - c2)",
                }
            )

    # 4. Partition scaling paired t-tests (80/20 vs 20/80)
    p20 = summary[np.isclose(summary["partition"], 0.20)].set_index(["dataset", "classifier"])
    p80 = summary[np.isclose(summary["partition"], 0.80)].set_index(["dataset", "classifier"])
    common = p20.index.intersection(p80.index)
    diff_all = p80.loc[common, "test_acc_mean"] - p20.loc[common, "test_acc_mean"]
    t_all, p_all = stats.ttest_rel(
        p80.loc[common, "test_acc_mean"], p20.loc[common, "test_acc_mean"]
    )
    rows.append(
        {
            "family": "partition_ttest_cells",
            "scope": "all_4_datasets_20_cells",
            "comparison": "80_vs_20",
            "n_blocks": len(common),
            "statistic": float(t_all),
            "p_value": float(p_all),
            "p_holm": np.nan,
            "aux_stat": float(diff_all.mean() * 100.0),
            "aux_p": np.nan,
            "note": "aux_stat=mean delta in percentage points (pp)",
        }
    )

    no_stu = [idx for idx in common if idx[0] != "student"]
    diff_ns = p80.loc[no_stu, "test_acc_mean"] - p20.loc[no_stu, "test_acc_mean"]
    t_ns, p_ns = stats.ttest_rel(
        p80.loc[no_stu, "test_acc_mean"], p20.loc[no_stu, "test_acc_mean"]
    )
    rows.append(
        {
            "family": "partition_ttest_cells",
            "scope": "excl_student_15_cells",
            "comparison": "80_vs_20",
            "n_blocks": len(no_stu),
            "statistic": float(t_ns),
            "p_value": float(p_ns),
            "p_holm": np.nan,
            "aux_stat": float(diff_ns.mean() * 100.0),
            "aux_p": np.nan,
            "note": "aux_stat=mean delta in percentage points (pp)",
        }
    )

    # Per-dataset seed-level (n=3) and descriptive (n=15) paired t-tests
    for ds in sorted(raw["dataset"].unique()):
        sub = raw[raw["dataset"] == ds]
        s20 = sub[np.isclose(sub["partition"], 0.20)].groupby("seed")["score_test"].mean()
        s80 = sub[np.isclose(sub["partition"], 0.80)].groupby("seed")["score_test"].mean()
        t_seed, p_seed = stats.ttest_rel(s80, s20)
        rows.append(
            {
                "family": "partition_ttest_seed_level",
                "scope": ds,
                "comparison": "80_vs_20_n3_seeds",
                "n_blocks": len(s20),
                "statistic": float(t_seed),
                "p_value": float(p_seed),
                "p_holm": np.nan,
                "aux_stat": float((s80 - s20).mean() * 100.0),
                "aux_p": np.nan,
                "note": "Seed-averaged across 5 classifiers (n=3); aux_stat=delta (pp)",
            }
        )

        c20 = sub[np.isclose(sub["partition"], 0.20)].set_index(["classifier", "seed"])["score_test"]
        c80 = sub[np.isclose(sub["partition"], 0.80)].set_index(["classifier", "seed"])["score_test"]
        idx = c20.index.intersection(c80.index)
        t_desc, p_desc = stats.ttest_rel(c80.loc[idx], c20.loc[idx])
        rows.append(
            {
                "family": "partition_ttest_descriptive",
                "scope": ds,
                "comparison": "80_vs_20_n15_clf_seed",
                "n_blocks": len(idx),
                "statistic": float(t_desc),
                "p_value": float(p_desc),
                "p_holm": np.nan,
                "aux_stat": float((c80.loc[idx] - c20.loc[idx]).mean() * 100.0),
                "aux_p": np.nan,
                "note": "Descriptive (n=15 classifier x seed pairs); aux_stat=delta (pp)",
            }
        )

    out_df = pd.DataFrame(rows)
    out_path = results_dir / "stats_tests.csv"
    out_df.to_csv(out_path, index=False)
    print(f"Saved statistical tests to: {out_path} ({len(out_df)} rows)")
    return out_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute and export statistical tests for benchmark results.")
    parser.add_argument(
        "--results-dir",
        type=str,
        default="results/v2_natural",
        help="Results directory containing summary_metrics.csv and raw_trials.csv.",
    )
    args = parser.parse_args()
    run_stats_tests(Path(args.results_dir))


if __name__ == "__main__":
    main()
