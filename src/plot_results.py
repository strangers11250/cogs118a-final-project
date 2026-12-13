"""Publication-grade figure, heatmap, and LaTeX/Markdown table generator.

Reads exported CSVs from results/ (raw_trials.csv, cv_grid_results.csv, summary_metrics.csv)
and generates figures in both results/figures/ and paper/figures/ (.pdf + 300-DPI .png),
plus CSV/Markdown/NeurIPS-booktabs LaTeX tables in results/tables/.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import PROJECT_ROOT, load_all_configs
from src.run_experiments import build_summary_table

sns.set_theme(style="whitegrid", context="paper", font_scale=1.15)
plt.rcParams.update(
    {
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
    }
)


def _save_figure(fig: plt.Figure, stem: str, out_dirs: list[Path]) -> None:
    """Save figure as both vector PDF (for LaTeX) and 300-DPI PNG across target directories."""
    for d in out_dirs:
        d.mkdir(parents=True, exist_ok=True)
        fig.savefig(d / f"{stem}.pdf")
        fig.savefig(d / f"{stem}.png", dpi=300)
    plt.close(fig)


def plot_test_accuracy_heatmap(summary_df: pd.DataFrame, out_dirs: list[Path]) -> None:
    """Fig 1: Annotated test accuracy heatmaps (Classifier x Dataset) for each partition."""
    partitions = sorted(summary_df["partition"].unique())
    fig, axes = plt.subplots(1, len(partitions), figsize=(4.6 * len(partitions), 4.4), sharey=True)
    if len(partitions) == 1:
        axes = [axes]

    vmin = max(0.5, float(summary_df["test_acc_mean"].min()) - 0.02)
    vmax = min(1.0, float(summary_df["test_acc_mean"].max()) + 0.01)

    for idx, (part, ax) in enumerate(zip(partitions, axes)):
        sub = summary_df[summary_df["partition"] == part]
        part_label = sub["partition_label"].iloc[0]
        mean_piv = sub.pivot(index="classifier_display", columns="dataset_display", values="test_acc_mean")
        std_piv = sub.pivot(index="classifier_display", columns="dataset_display", values="test_acc_std")

        annot = mean_piv.copy().astype(object)
        for r in mean_piv.index:
            for c in mean_piv.columns:
                m = mean_piv.loc[r, c]
                s = std_piv.loc[r, c]
                annot.loc[r, c] = f"{m:.3f}\n±{s:.3f}" if pd.notna(m) else ""

        sns.heatmap(
            mean_piv,
            ax=ax,
            annot=annot,
            fmt="",
            cmap="YlGnBu",
            vmin=vmin,
            vmax=vmax,
            cbar=(idx == len(partitions) - 1),
            linewidths=0.6,
            annot_kws={"size": 8},
        )
        ax.set_title(f"Train/Test Split: {part_label}")
        ax.set_xlabel("")
        ax.set_ylabel("Classifier" if idx == 0 else "")
        ax.tick_params(axis="x", rotation=20)

    fig.suptitle("Mean Test Accuracy (± SD Across Trials) by Classifier, Dataset, and Split", y=1.03, fontsize=12)
    _save_figure(fig, "fig1_test_accuracy_heatmap", out_dirs)


def plot_partition_learning_curves(raw_df: pd.DataFrame, out_dirs: list[Path]) -> None:
    """Fig 2: Test accuracy vs. training partition (20/80 -> 50/50 -> 80/20) per dataset."""
    datasets = list(dict.fromkeys(raw_df["dataset_display"]))
    fig, axes = plt.subplots(1, len(datasets), figsize=(4.6 * len(datasets), 4.0), sharey=False)
    if len(datasets) == 1:
        axes = [axes]

    for idx, (ds_name, ax) in enumerate(zip(datasets, axes)):
        sub = raw_df[raw_df["dataset_display"] == ds_name].copy()
        sub["train_pct"] = (sub["partition"] * 100).round().astype(int)
        sns.lineplot(
            data=sub,
            x="train_pct",
            y="score_test",
            hue="classifier_display",
            style="classifier_display",
            markers=True,
            dashes=False,
            errorbar="sd",
            linewidth=1.9,
            markersize=7,
            ax=ax,
        )
        ax.set_title(ds_name)
        ax.set_xlabel("Training Set Percentage (%)")
        ax.set_xticks(sorted(sub["train_pct"].unique()))
        ax.set_xticklabels([f"{p}%\n({p}/{100 - p})" for p in sorted(sub["train_pct"].unique())])
        ax.set_ylabel("Test Accuracy" if idx == 0 else "")
        if idx < len(datasets) - 1 and ax.get_legend() is not None:
            ax.get_legend().remove()
        elif ax.get_legend() is not None:
            ax.legend(title="Classifier", bbox_to_anchor=(1.03, 1.0), loc="upper left")

    fig.suptitle("Scaling of Test Accuracy Across Training Partitions (20/80, 50/50, 80/20)", y=1.04, fontsize=12)
    _save_figure(fig, "fig2_partition_learning_curves", out_dirs)


def plot_classifier_rankings_and_gaps(summary_df: pd.DataFrame, out_dirs: list[Path]) -> None:
    """Fig 3: Cross-dataset average rank order + Train/Val/Test generalization comparison."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4))

    # Left panel: Average rank across datasets (1 = Best) per split
    rank_order = (
        summary_df.groupby("classifier_display")["rank_test"]
        .mean()
        .sort_values(ascending=True)
        .index.tolist()
    )
    sns.barplot(
        data=summary_df,
        y="classifier_display",
        x="rank_test",
        hue="partition_label",
        order=rank_order,
        errorbar=None,
        palette="Blues_d",
        ax=ax1,
    )
    ax1.set_title("Mean Classifier Rank Across Datasets (1 = Best)")
    ax1.set_xlabel("Average Rank (Lower is Better)")
    ax1.set_ylabel("")
    ax1.legend(title="Split", loc="lower right")

    # Right panel: Train vs. CV Validation vs. Test accuracy averaged across datasets (80/20 split)
    max_part = summary_df["partition"].max()
    sub80 = summary_df[summary_df["partition"] == max_part]
    part_lbl = sub80["partition_label"].iloc[0]
    melted = (
        sub80.groupby("classifier_display", as_index=False)[
            ["train_acc_mean", "val_acc_mean", "test_acc_mean"]
        ]
        .mean()
        .rename(
            columns={
                "train_acc_mean": "Train",
                "val_acc_mean": "CV Validation",
                "test_acc_mean": "Test",
            }
        )
        .melt(id_vars="classifier_display", var_name="Split", value_name="Accuracy")
    )
    sns.barplot(
        data=melted,
        x="classifier_display",
        y="Accuracy",
        hue="Split",
        order=rank_order,
        palette="Set2",
        ax=ax2,
    )
    ymin = max(0.5, float(melted["Accuracy"].min()) - 0.05)
    ax2.set_ylim(ymin, 1.01)
    ax2.set_title(f"Mean Train vs. CV Validation vs. Test Accuracy ({part_lbl} Split)")
    ax2.set_xlabel("")
    ax2.set_ylabel("Mean Accuracy Across Datasets")
    ax2.tick_params(axis="x", rotation=22)
    ax2.legend(title="Evaluation Split", loc="lower right")

    fig.tight_layout()
    _save_figure(fig, "fig3_classifier_rankings", out_dirs)


def plot_2d_hyperparam_heatmaps(cv_df: pd.DataFrame, out_dirs: list[Path]) -> None:
    """Fig 4: 2D CV validation accuracy heatmaps for multi-parameter classifier families."""
    candidate_specs = [
        ("svm_rbf", [("param_C", "param_gamma")]),
        ("xgboost", [("param_max_depth", "param_learning_rate"), ("param_n_estimators", "param_max_depth")]),
        ("random_forest", [("param_n_estimators", "param_max_features")]),
        ("mlp", [("param_hidden_layer_sizes", "param_alpha")]),
    ]
    max_part = cv_df["partition"].max()
    ref_ds = cv_df["dataset"].iloc[0]
    ref_ds_display = cv_df["dataset_display"].iloc[0]
    sub_base = cv_df[(cv_df["dataset"] == ref_ds) & (cv_df["partition"] == max_part)]

    available: list[tuple[str, str, str, str]] = []
    for clf_k, pairs in candidate_specs:
        if clf_k not in sub_base["classifier"].values:
            continue
        csub = sub_base[sub_base["classifier"] == clf_k]
        clf_disp = csub["classifier_display"].iloc[0]
        for px, py in pairs:
            if px in csub.columns and py in csub.columns and csub[px].nunique() > 1 and csub[py].nunique() > 1:
                available.append(
                    (clf_k, px, py, f"{clf_disp}: {px.replace('param_', '')} vs. {py.replace('param_', '')}")
                )
                break
    if not available:
        return

    ncols = min(2, len(available))
    nrows = int(np.ceil(len(available) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.8 * ncols, 4.4 * nrows))
    axes_flat = np.atleast_1d(axes).ravel()

    for ax, (clf_k, px, py, title) in zip(axes_flat, available):
        sub = sub_base[sub_base["classifier"] == clf_k].copy()
        piv = (
            sub.groupby([px, py], as_index=False)["mean_val_score"]
            .mean()
            .pivot(index=px, columns=py, values="mean_val_score")
        )
        sns.heatmap(
            piv,
            ax=ax,
            annot=True,
            fmt=".3f",
            cmap="viridis",
            linewidths=0.5,
            annot_kws={"size": 8.5},
        )
        ax.set_title(title)
        ax.set_xlabel(py.replace("param_", ""))
        ax.set_ylabel(px.replace("param_", ""))

    for extra_ax in axes_flat[len(available) :]:
        extra_ax.set_visible(False)

    part_lbl = sub_base["partition_label"].iloc[0]
    fig.suptitle(
        f"Inner-CV Validation Accuracy Heatmaps ({ref_ds_display}, {part_lbl} Split)",
        y=1.02,
        fontsize=12,
    )
    fig.tight_layout()
    _save_figure(fig, "fig4_hyperparam_heatmaps", out_dirs)


def plot_1d_bias_variance_curves(cv_df: pd.DataFrame, out_dirs: list[Path]) -> None:
    """Fig 5: 1D Train vs. CV Validation sensitivity curves w.r.t. key hyperparameters."""
    curve_specs = [
        ("svm_rbf", "param_C", True, "SVM (RBF): Regularization C"),
        ("logistic_regression", "param_C", True, "Logistic Regression: C"),
        ("knn", "param_n_neighbors", False, "KNN: Number of Neighbors (k)"),
        ("mlp", "param_alpha", True, "MLP: L2 Weight Decay (alpha)"),
        ("xgboost", "param_max_depth", False, "XGBoost: Max Tree Depth"),
        ("random_forest", "param_max_features", False, "Random Forest: Max Features"),
    ]
    max_part = cv_df["partition"].max()
    ref_ds = cv_df["dataset"].iloc[0]
    ref_ds_display = cv_df["dataset_display"].iloc[0]
    sub_base = cv_df[(cv_df["dataset"] == ref_ds) & (cv_df["partition"] == max_part)]

    valid = []
    for clf_k, pcol, log_x, title in curve_specs:
        if clf_k in sub_base["classifier"].values and pcol in sub_base.columns:
            csub = sub_base[sub_base["classifier"] == clf_k]
            if csub[pcol].dropna().nunique() > 1:
                valid.append((clf_k, pcol, log_x, title))
    if not valid:
        return

    ncols = min(3, len(valid))
    nrows = int(np.ceil(len(valid) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.5 * ncols, 3.8 * nrows))
    axes_flat = np.atleast_1d(axes).ravel()

    for ax, (clf_k, pcol, log_x, title) in zip(axes_flat, valid):
        csub = sub_base[sub_base["classifier"] == clf_k].copy()
        num_vals = pd.to_numeric(csub[pcol], errors="coerce")
        is_numeric = num_vals.notna().all()
        if is_numeric:
            csub["_x"] = num_vals
            agg = csub.groupby("_x", as_index=False).agg(
                train_mean=("mean_train_score", "mean"),
                val_mean=("mean_val_score", "mean"),
                val_std=("mean_val_score", "std"),
            ).sort_values("_x")
            x_vals = agg["_x"].to_numpy()
            ax.plot(x_vals, agg["train_mean"], "--o", label="CV Train", linewidth=1.8)
            ax.plot(x_vals, agg["val_mean"], "-s", label="CV Validation", linewidth=1.8)
            std = agg["val_std"].fillna(0.0).to_numpy()
            ax.fill_between(x_vals, agg["val_mean"] - std, agg["val_mean"] + std, alpha=0.18)
            if log_x and np.all(x_vals > 0):
                ax.set_xscale("log")
        else:
            csub["_x"] = csub[pcol].astype(str)
            agg = csub.groupby("_x", as_index=False).agg(
                train_mean=("mean_train_score", "mean"),
                val_mean=("mean_val_score", "mean"),
            )
            xpos = np.arange(len(agg))
            ax.plot(xpos, agg["train_mean"], "--o", label="CV Train", linewidth=1.8)
            ax.plot(xpos, agg["val_mean"], "-s", label="CV Validation", linewidth=1.8)
            ax.set_xticks(xpos)
            ax.set_xticklabels(agg["_x"], rotation=20)

        ax.set_title(title)
        ax.set_xlabel(pcol.replace("param_", ""))
        ax.set_ylabel("Accuracy")
        ax.legend(loc="best")

    for extra_ax in axes_flat[len(valid) :]:
        extra_ax.set_visible(False)

    part_lbl = sub_base["partition_label"].iloc[0]
    fig.suptitle(
        f"Hyperparameter Bias-Variance Curves: Train vs. CV Validation ({ref_ds_display}, {part_lbl})",
        y=1.03,
        fontsize=12,
    )
    fig.tight_layout()
    _save_figure(fig, "fig5_bias_variance_curves", out_dirs)


def plot_accuracy_vs_runtime(summary_df: pd.DataFrame, out_dirs: list[Path]) -> None:
    """Fig 6: Pareto trade-off between CV+fit runtime and test accuracy on the 80/20 split."""
    max_part = summary_df["partition"].max()
    sub = summary_df[summary_df["partition"] == max_part].copy()
    part_lbl = sub["partition_label"].iloc[0]
    sub = sub.rename(columns={"classifier_display": "Classifier", "dataset_display": "Dataset"})

    fig, ax = plt.subplots(figsize=(7.2, 4.5))
    sns.scatterplot(
        data=sub,
        x="elapsed_sec_mean",
        y="test_acc_mean",
        hue="Classifier",
        style="Dataset",
        s=120,
        ax=ax,
    )
    ax.set_xscale("log")
    ax.set_xlabel("Mean CV + Training Time per Trial (seconds, log scale)")
    ax.set_ylabel("Mean Test Accuracy")
    ax.set_title(f"Test Accuracy vs. Computational Cost ({part_lbl} Split)")
    ax.legend(bbox_to_anchor=(1.02, 1.0), loc="upper left")
    fig.tight_layout()
    _save_figure(fig, "fig6_accuracy_vs_runtime", out_dirs)


def _escape_latex(text: str) -> str:
    return (
        str(text)
        .replace("\\", "\\textbackslash{}")
        .replace("_", "\\_")
        .replace("%", "\\%")
        .replace("&", "\\&")
        .replace("#", "\\#")
    )


def export_publication_tables(summary_df: pd.DataFrame, tables_dir: Path) -> None:
    """Export CSV, Markdown, and NeurIPS booktabs LaTeX tables with bolded column winners."""
    tables_dir.mkdir(parents=True, exist_ok=True)

    # 1. Clean CSV + Markdown full summary
    summary_df.to_csv(tables_dir / "table_full_summary.csv", index=False)

    md_lines = [
        "| Split | Dataset | Classifier | Train Acc | CV Val Acc | Test Acc | Test F1 | Rank | Best Params |",
        "| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for _, r in summary_df.sort_values(["partition", "dataset", "rank_test"]).iterrows():
        md_lines.append(
            f"| {r['partition_label']} | {r['dataset_display']} | {r['classifier_display']} | "
            f"{r['train_acc_mean']:.4f}±{r['train_acc_std']:.4f} | "
            f"{r['val_acc_mean']:.4f}±{r['val_acc_std']:.4f} | "
            f"{r['test_acc_mean']:.4f}±{r['test_acc_std']:.4f} | "
            f"{r['test_f1_mean']:.4f}±{r['test_f1_std']:.4f} | "
            f"{r['rank_test']:.1f} | `{r['modal_best_params']}` |"
        )
    (tables_dir / "table_full_summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # 2. NeurIPS booktabs LaTeX table: Test Accuracy (Mean +/- Std) across Splits x Datasets
    datasets = list(dict.fromkeys(summary_df["dataset"]))
    ds_labels = {d: summary_df[summary_df["dataset"] == d]["dataset_display"].iloc[0] for d in datasets}
    classifiers = list(dict.fromkeys(summary_df["classifier"]))
    clf_labels = {c: summary_df[summary_df["classifier"] == c]["classifier_display"].iloc[0] for c in classifiers}
    partitions = sorted(summary_df["partition"].unique())

    col_spec = "ll" + "c" * len(datasets)
    tex = [
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption{Mean test classification accuracy ($\\pm$ SD across trials) across train/test partitions and UCI datasets. Best classifier per dataset and split is shown in \\textbf{bold}.}",
        "\\label{tab:test_accuracy}",
        "\\small",
        f"\\begin{{tabular}}{{{col_spec}}}",
        "\\toprule",
        "Split & Classifier & " + " & ".join(_escape_latex(ds_labels[d]) for d in datasets) + " \\\\",
        "\\midrule",
    ]

    for p_idx, part in enumerate(partitions):
        psub = summary_df[summary_df["partition"] == part]
        part_lbl = psub["partition_label"].iloc[0]
        best_by_ds = {
            d: psub[psub["dataset"] == d]["test_acc_mean"].max()
            for d in datasets
        }
        for c_idx, clf_k in enumerate(classifiers):
            split_cell = _escape_latex(part_lbl) if c_idx == 0 else ""
            row_cells = [split_cell, _escape_latex(clf_labels[clf_k])]
            for d in datasets:
                match = psub[(psub["dataset"] == d) & (psub["classifier"] == clf_k)]
                if match.empty:
                    row_cells.append("--")
                else:
                    m = float(match["test_acc_mean"].iloc[0])
                    s = float(match["test_acc_std"].iloc[0])
                    val_str = f"{m:.4f} $\\pm$ {s:.4f}"
                    if np.isclose(m, best_by_ds[d], atol=1e-6):
                        val_str = f"\\textbf{{{m:.4f}}} $\\pm$ {s:.4f}"
                    row_cells.append(val_str)
            tex.append(" & ".join(row_cells) + " \\\\")
        if p_idx < len(partitions) - 1:
            tex.append("\\midrule")

    tex.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])
    (tables_dir / "table_test_accuracy.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")

    # 3. Appendix LaTeX table: Train / CV Val / Test accuracies + Best Hyperparameters
    app_tex = [
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption{Cross-validated training, validation, and test accuracies with modal selected hyperparameters across partitions.}",
        "\\label{tab:appendix_cv_full}",
        "\\scriptsize",
        "\\begin{tabular}{lllcccl}",
        "\\toprule",
        "Split & Dataset & Classifier & Train Acc & CV Val Acc & Test Acc & Selected Hyperparameters \\\\",
        "\\midrule",
    ]
    for p_idx, part in enumerate(partitions):
        psub = summary_df[summary_df["partition"] == part]
        for _, r in psub.iterrows():
            params_short = _escape_latex(str(r["modal_best_params"]))
            app_tex.append(
                f"{_escape_latex(r['partition_label'])} & "
                f"{_escape_latex(r['dataset_display'])} & "
                f"{_escape_latex(r['classifier_display'])} & "
                f"{r['train_acc_mean']:.4f} & "
                f"{r['val_acc_mean']:.4f} & "
                f"{r['test_acc_mean']:.4f} & "
                f"\\texttt{{{params_short}}} \\\\"
            )
        if p_idx < len(partitions) - 1:
            app_tex.append("\\midrule")
    app_tex.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])
    (tables_dir / "table_train_val_test_appendix.tex").write_text(
        "\n".join(app_tex) + "\n", encoding="utf-8"
    )


def generate_all_outputs(
    results_dir: Path,
    figure_dirs: list[Path],
) -> None:
    """Load exported CSVs from results_dir and produce all figures and tables."""
    raw_path = results_dir / "raw_trials.csv"
    cv_path = results_dir / "cv_grid_results.csv"
    summary_path = results_dir / "summary_metrics.csv"

    if not raw_path.exists():
        raise FileNotFoundError(
            f"Missing {raw_path}. Run `python -m src.run_experiments` first to export result CSVs."
        )

    raw_df = pd.read_csv(raw_path)
    summary_df = pd.read_csv(summary_path) if summary_path.exists() else build_summary_table(raw_df)

    plot_test_accuracy_heatmap(summary_df, figure_dirs)
    plot_partition_learning_curves(raw_df, figure_dirs)
    plot_classifier_rankings_and_gaps(summary_df, figure_dirs)
    plot_accuracy_vs_runtime(summary_df, figure_dirs)

    if cv_path.exists():
        cv_df = pd.read_csv(cv_path)
        plot_2d_hyperparam_heatmaps(cv_df, figure_dirs)
        plot_1d_bias_variance_curves(cv_df, figure_dirs)

    export_publication_tables(summary_df, results_dir / "tables")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate COGS 118A figures and LaTeX tables.")
    parser.add_argument("--results-dir", type=str, default=None, help="Directory containing exported CSVs.")
    parser.add_argument("--paper-figures-dir", type=str, default=None, help="Optional extra figure output dir.")
    args, _ = parser.parse_known_args()

    env, experiment_cfg, _, _ = load_all_configs()
    res_cfg_rel = args.results_dir or experiment_cfg.get("results_dir")
    results_dir = Path(res_cfg_rel) if res_cfg_rel else env.results_dir
    if not results_dir.is_absolute():
        results_dir = PROJECT_ROOT / results_dir

    fig_cfg_rel = args.paper_figures_dir or experiment_cfg.get("paper_figures_dir")
    paper_fig_dir = Path(fig_cfg_rel) if fig_cfg_rel else env.paper_figures_dir
    if not paper_fig_dir.is_absolute():
        paper_fig_dir = PROJECT_ROOT / paper_fig_dir

    figure_dirs = [results_dir / "figures", paper_fig_dir]
    generate_all_outputs(results_dir, figure_dirs)

    print("Generated figures (.pdf + .png):")
    for f in sorted((results_dir / "figures").glob("*.png")):
        print(f"  - {f}")
    print("Generated tables (.csv, .md, .tex):")
    for t in sorted((results_dir / "tables").glob("table_*")):
        print(f"  - {t}")


if __name__ == "__main__":
    main()
