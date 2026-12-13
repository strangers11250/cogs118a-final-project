"""Publication-grade figure, heatmap, and LaTeX/Markdown table generator.

Reads exported CSVs from results/ (raw_trials.csv, cv_grid_results.csv, summary_metrics.csv)
and generates print-scaled vector PDF + 300-DPI PNG figures in results/figures/ and
paper/figures/, plus CSV/Markdown/NeurIPS-booktabs LaTeX tables in results/tables/.

Supports both legacy and V2 CSV schemas (fit_cv_sec, sec_per_config, n_train_effective,
majority_baseline, param_agreement) gracefully.
"""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import PROJECT_ROOT, load_all_configs
from src.run_experiments import build_summary_table

# ---------------------------------------------------------------------------
# Print-scaled typography for NeurIPS 5.5 in text column (renders at 7-9 pt)
# ---------------------------------------------------------------------------
sns.set_theme(style="whitegrid", context="paper", font_scale=1.35)
plt.rcParams.update(
    {
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.05,
        "axes.titlesize": 12.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 11.5,
        "xtick.labelsize": 10.5,
        "ytick.labelsize": 10.5,
        "legend.fontsize": 10.2,
        "legend.title_fontsize": 10.8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)

# ---------------------------------------------------------------------------
# Canonical short labels & colorblind-safe Okabe-Ito palette
# ---------------------------------------------------------------------------
SHORT_DATASET = {
    "adult": "Adult",
    "student": "Student",
    "wine_quality": "Wine",
    "spambase": "Spambase",
}

SHORT_CLASSIFIER = {
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
    "svm_rbf": "SVM (RBF)",
    "mlp": "MLP",
    "knn": "KNN",
    "logistic_regression": "Logistic Reg.",
}

ABBREV_CLASSIFIER = {
    "random_forest": "RF",
    "xgboost": "XGB",
    "svm_rbf": "SVM",
    "mlp": "MLP",
    "knn": "KNN",
    "logistic_regression": "LR",
}

CLASSIFIER_PALETTE = {
    "Random Forest": "#0072B2",
    "XGBoost": "#D55E00",
    "SVM (RBF)": "#009E73",
    "KNN": "#CC79A7",
    "Logistic Reg.": "#E69F00",
    "MLP": "#56B4E9",
}

CLASSIFIER_MARKERS = {
    "Random Forest": "o",
    "XGBoost": "s",
    "SVM (RBF)": "^",
    "KNN": "D",
    "Logistic Reg.": "v",
    "MLP": "P",
}

DATASET_MARKERS = {
    "Student": "o",
    "Wine": "s",
    "Spambase": "^",
    "Adult": "D",
}

_FALLBACK_COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#332288"]
_FALLBACK_MARKERS = ["o", "s", "^", "D", "v", "P", "X"]


def _short_ds(ds_key: str, fallback: str | None = None) -> str:
    return SHORT_DATASET.get(str(ds_key), fallback or str(ds_key))


def _short_clf(clf_key: str, fallback: str | None = None) -> str:
    return SHORT_CLASSIFIER.get(str(clf_key), fallback or str(clf_key))


def _abbrev_clf(clf_key: str, fallback: str | None = None) -> str:
    return ABBREV_CLASSIFIER.get(str(clf_key), _short_clf(clf_key, fallback))


def _clf_color(clf_short: str, idx: int = 0) -> str:
    return CLASSIFIER_PALETTE.get(clf_short, _FALLBACK_COLORS[idx % len(_FALLBACK_COLORS)])


def _clf_marker(clf_short: str, idx: int = 0) -> str:
    return CLASSIFIER_MARKERS.get(clf_short, _FALLBACK_MARKERS[idx % len(_FALLBACK_MARKERS)])


def _first_col(df: pd.DataFrame, candidates: list[str]) -> str | None:
    for col in candidates:
        if col in df.columns and df[col].notna().any():
            return col
    return None


def _get_rank_order(summary_df: pd.DataFrame) -> list[str]:
    """Return classifier keys ordered by overall mean rank_test (best first)."""
    if "rank_test" in summary_df.columns:
        return (
            summary_df.groupby("classifier")["rank_test"]
            .mean()
            .sort_values(ascending=True)
            .index.tolist()
        )
    return list(dict.fromkeys(summary_df["classifier"]))


def _format_param_value(val: object) -> str:
    """Format hyperparameter tick labels cleanly (integers without '.0', compact sci notation)."""
    if pd.isna(val):
        return ""
    s = str(val).strip()
    try:
        f = float(s)
    except ValueError:
        return s
    if np.isfinite(f):
        if f.is_integer() and abs(f) >= 1.0:
            return str(int(round(f)))
        if 0.0 < abs(f) < 1e-2:
            exp = int(np.floor(np.log10(abs(f))))
            mant = f / (10.0**exp)
            if np.isclose(mant, round(mant), atol=1e-6):
                return f"{int(round(mant))}e{exp}"
            return f"{mant:.1g}e{exp}"
        return f"{f:g}"
    return s


def _sort_param_values(pcol: str, values: list[object]) -> list[object]:
    """Sort hyperparameter axis values logically (never lexicographical chaos)."""
    if pcol == "param_max_features":
        preferred = ["log2", "sqrt", "0.3", "0.5"]
        order_map = {v: i for i, v in enumerate(preferred)}
        return sorted(values, key=lambda x: (order_map.get(str(x).strip(), 99), str(x)))

    if pcol == "param_weights":
        preferred = ["uniform", "distance"]
        order_map = {v: i for i, v in enumerate(preferred)}
        return sorted(values, key=lambda x: (order_map.get(str(x).strip(), 99), str(x)))

    if pcol == "param_gamma":
        def _gamma_key(v: object) -> tuple[int, float, str]:
            s = str(v).strip()
            try:
                return (0, float(s), s)
            except ValueError:
                special = {"scale": 0, "auto": 1}
                return (1, float(special.get(s, 99)), s)

        return sorted(values, key=_gamma_key)

    if pcol == "param_hidden_layer_sizes":
        def _hls_key(v: object) -> tuple[int, int, str]:
            s = str(v).strip()
            try:
                parsed = ast.literal_eval(s)
                if isinstance(parsed, (list, tuple)):
                    return (len(parsed), sum(int(x) for x in parsed), s)
            except Exception:
                pass
            return (99, 0, s)

        return sorted(values, key=_hls_key)

    # Default: numeric ascending if all values parse as float, else string sort
    try:
        return sorted(values, key=lambda x: float(str(x).strip()))
    except ValueError:
        return sorted(values, key=lambda x: str(x))


def _save_figure(fig: plt.Figure, stem: str, out_dirs: list[Path]) -> None:
    """Save figure as both vector PDF (for LaTeX) and 300-DPI PNG across target directories."""
    for d in out_dirs:
        d.mkdir(parents=True, exist_ok=True)
        fig.savefig(d / f"{stem}.pdf")
        fig.savefig(d / f"{stem}.png", dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 1: Annotated Test Accuracy Heatmaps
# ---------------------------------------------------------------------------
def plot_test_accuracy_heatmap(summary_df: pd.DataFrame, out_dirs: list[Path]) -> None:
    """Fig 1: Annotated test accuracy heatmaps (Classifier x Dataset) for each partition."""
    partitions = sorted(summary_df["partition"].unique())
    rank_order = _get_rank_order(summary_df)
    ds_keys = list(dict.fromkeys(summary_df["dataset"]))

    clf_labels = [_short_clf(c) for c in rank_order]
    ds_labels = [_short_ds(d) for d in ds_keys]

    n_parts = len(partitions)
    fig_w = min(8.2, 2.45 * n_parts + 0.85)
    fig_h = max(3.3, 0.58 * len(rank_order) + 0.85)

    fig = plt.figure(figsize=(fig_w, fig_h))
    gs = fig.add_gridspec(1, n_parts + 1, width_ratios=[1.0] * n_parts + [0.055], wspace=0.08)
    axes = [fig.add_subplot(gs[0, i]) for i in range(n_parts)]
    cbar_ax = fig.add_subplot(gs[0, n_parts])

    vmin = max(0.45, float(summary_df["test_acc_mean"].min()) - 0.02)
    vmax = min(1.0, float(summary_df["test_acc_mean"].max()) + 0.01)
    cmap = plt.get_cmap("YlGnBu")
    norm = mcolors.Normalize(vmin=vmin, vmax=vmax)

    for idx, (part, ax) in enumerate(zip(partitions, axes)):
        sub = summary_df[summary_df["partition"] == part].copy()
        part_label = str(sub["partition_label"].iloc[0])

        mean_piv = (
            sub.pivot(index="classifier", columns="dataset", values="test_acc_mean")
            .reindex(index=rank_order, columns=ds_keys)
        )
        std_piv = (
            sub.pivot(index="classifier", columns="dataset", values="test_acc_std")
            .reindex(index=rank_order, columns=ds_keys)
        )

        sns.heatmap(
            mean_piv,
            ax=ax,
            annot=False,
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            cbar=(idx == n_parts - 1),
            cbar_ax=cbar_ax if idx == n_parts - 1 else None,
            linewidths=0.6,
            linecolor="white",
        )

        # Annotate cells with contrast-aware text and bold/box column winners
        for c_idx, d_key in enumerate(ds_keys):
            col_vals = mean_piv[d_key].dropna()
            col_max = float(col_vals.max()) if not col_vals.empty else np.nan
            for r_idx, c_key in enumerate(rank_order):
                m = mean_piv.loc[c_key, d_key]
                s = std_piv.loc[c_key, d_key]
                if pd.isna(m):
                    continue
                is_winner = pd.notna(col_max) and np.isclose(float(m), col_max, atol=1e-6)
                rgba = cmap(norm(float(m)))
                lum = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
                txt_color = "white" if lum < 0.50 else "#111111"

                s_val = float(s) if pd.notna(s) else 0.0
                s_str = "<.001" if (0.0 < s_val < 0.0005) else f"{s_val:.3f}"
                ax.text(
                    c_idx + 0.5,
                    r_idx + 0.5,
                    f"{m:.3f}\n±{s_str}",
                    ha="center",
                    va="center",
                    fontsize=9.2,
                    fontweight="bold" if is_winner else "normal",
                    color=txt_color,
                    zorder=5,
                )
                if is_winner:
                    rect = mpatches.Rectangle(
                        (c_idx + 0.04, r_idx + 0.04),
                        0.92,
                        0.92,
                        fill=False,
                        edgecolor=txt_color,
                        linewidth=1.35,
                        zorder=4,
                    )
                    ax.add_patch(rect)

        ax.set_title(f"Split: {part_label}", pad=6)
        ax.set_xlabel("")
        ax.set_xticks(np.arange(len(ds_labels)) + 0.5)
        ax.set_xticklabels(ds_labels, rotation=0, ha="center", fontsize=10.0)
        ax.set_yticks(np.arange(len(clf_labels)) + 0.5)
        if idx == 0:
            ax.set_yticklabels(clf_labels, rotation=0, fontsize=10.2)
            ax.set_ylabel("")
        else:
            ax.set_yticklabels([])
            ax.set_ylabel("")
            ax.tick_params(axis="y", length=0)

    cbar_ax.set_ylabel("Mean Test Accuracy", fontsize=11.0)
    _save_figure(fig, "fig1_test_accuracy_heatmap", out_dirs)


# ---------------------------------------------------------------------------
# Figure 2: Partition Learning Curves with Majority Baseline & Jittered SD Bars
# ---------------------------------------------------------------------------
def plot_partition_learning_curves(
    raw_df: pd.DataFrame,
    out_dirs: list[Path],
    summary_df: pd.DataFrame | None = None,
) -> None:
    """Fig 2: Test accuracy vs. training partition (20/80 -> 50/50 -> 80/20) per dataset."""
    ds_keys = list(dict.fromkeys(raw_df["dataset"]))
    if summary_df is not None:
        clf_keys = [c for c in _get_rank_order(summary_df) if c in raw_df["classifier"].values]
    else:
        clf_keys = list(dict.fromkeys(raw_df["classifier"]))

    n_ds = len(ds_keys)
    if n_ds <= 3:
        nrows, ncols = 1, n_ds
        fig_w, fig_h = min(8.2, 2.75 * n_ds), 3.4
    else:
        ncols = 2
        nrows = int(np.ceil(n_ds / ncols))
        fig_w, fig_h = 8.0, 2.85 * nrows

    fig, axes = plt.subplots(nrows, ncols, figsize=(fig_w, fig_h), sharey=False)
    axes_flat = np.atleast_1d(axes).ravel()

    maj_col_sum = _first_col(summary_df, ["majority_baseline", "majority_baseline_mean"]) if summary_df is not None else None
    maj_col_raw = _first_col(raw_df, ["majority_baseline"])
    any_majority = False

    n_clf = len(clf_keys)
    # Small horizontal jitter (±1.2% step scaled cleanly) so error bars never collide
    jitter_step = 1.2 if n_clf <= 5 else 1.0
    offsets = [(i - (n_clf - 1) / 2.0) * jitter_step for i in range(n_clf)]

    legend_handles: list[object] = []
    legend_labels: list[str] = []

    for idx, (ds_key, ax) in enumerate(zip(ds_keys, axes_flat)):
        sub = raw_df[raw_df["dataset"] == ds_key].copy()
        sub["train_pct"] = (sub["partition"] * 100).round().astype(int)
        ticks = sorted(sub["train_pct"].unique())

        # Majority-class baseline dashed horizontal line
        maj_val = None
        if summary_df is not None and maj_col_sum is not None:
            m_series = summary_df.loc[summary_df["dataset"] == ds_key, maj_col_sum].dropna()
            if not m_series.empty:
                maj_val = float(m_series.mean())
        elif maj_col_raw is not None:
            m_series = sub[maj_col_raw].dropna()
            if not m_series.empty:
                maj_val = float(m_series.mean())

        min_curve_y = float(sub.groupby(["classifier", "train_pct"])["score_test"].mean().min())
        if maj_val is not None:
            # Draw horizontal line only when close enough not to crush the classifier curves
            if maj_val >= min_curve_y - 0.12:
                any_majority = True
                ax.axhline(maj_val, color="#666666", linestyle="--", linewidth=1.3, zorder=1)

        for c_i, clf_key in enumerate(clf_keys):
            csub = sub[sub["classifier"] == clf_key]
            if csub.empty:
                continue
            agg = (
                csub.groupby("train_pct", as_index=False)["score_test"]
                .agg(mean="mean", std="std")
                .sort_values("train_pct")
            )
            agg["std"] = agg["std"].fillna(0.0)
            clf_short = _short_clf(clf_key)
            color = _clf_color(clf_short, c_i)
            marker = _clf_marker(clf_short, c_i)
            x_jit = agg["train_pct"].to_numpy(dtype=float) + offsets[c_i]

            line = ax.errorbar(
                x_jit,
                agg["mean"].to_numpy(),
                yerr=agg["std"].to_numpy(),
                fmt="-",
                marker=marker,
                color=color,
                linewidth=1.55,
                markersize=5.2,
                capsize=2.6,
                elinewidth=1.05,
                label=clf_short,
                zorder=3,
            )
            if idx == 0:
                legend_handles.append(line)
                legend_labels.append(clf_short)

        title_str = f"{_short_ds(ds_key)} (Maj. {maj_val:.3f})" if maj_val is not None else _short_ds(ds_key)
        ax.set_title(title_str, pad=5)
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{p}%\n({p}/{100 - p})" for p in ticks])
        ax.set_xlim(min(ticks) - 6.0, max(ticks) + 6.0)
        if idx % ncols == 0:
            ax.set_ylabel("Test Accuracy")
        else:
            ax.set_ylabel("")
        if idx // ncols == nrows - 1:
            ax.set_xlabel("Training Split (%)")
        else:
            ax.set_xlabel("")

    for extra_ax in axes_flat[n_ds:]:
        extra_ax.set_visible(False)

    if any_majority:
        maj_handle = mlines.Line2D([], [], color="#666666", linestyle="--", linewidth=1.2)
        legend_handles.append(maj_handle)
        legend_labels.append("Majority Baseline")

    fig.legend(
        legend_handles,
        legend_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.03),
        ncol=min(len(legend_handles), 6),
        frameon=False,
        columnspacing=1.1,
        handletextpad=0.45,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    _save_figure(fig, "fig2_partition_learning_curves", out_dirs)


# ---------------------------------------------------------------------------
# Figure 3: Classifier Rankings & Train/Val/Test Gaps (Legends ABOVE Panels!)
# ---------------------------------------------------------------------------
def plot_classifier_rankings_and_gaps(summary_df: pd.DataFrame, out_dirs: list[Path]) -> None:
    """Fig 3: Cross-dataset average rank order + Train/Val/Test generalization comparison."""
    df = summary_df.copy()
    df["clf_short"] = [
        _short_clf(c, d) for c, d in zip(df["classifier"], df["classifier_display"])
    ]

    rank_keys = _get_rank_order(df)
    rank_order = [_short_clf(c) for c in rank_keys]

    part_order = [
        str(df.loc[df["partition"] == p, "partition_label"].iloc[0])
        for p in sorted(df["partition"].unique())
    ]

    # Harmonious cohesive palette across both panels
    split_palette = ["#9ecae1", "#4292c6", "#08519c"][: len(part_order)]
    eval_palette = ["#b3cde3", "#4eb3d3", "#0868ac"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.2, 3.85))

    # Left panel: Average rank across datasets (1 = Best) per split
    sns.barplot(
        data=df,
        y="clf_short",
        x="rank_test",
        hue="partition_label",
        order=rank_order,
        hue_order=part_order,
        errorbar=None,
        palette=split_palette,
        ax=ax1,
    )
    ax1.set_xlim(0.8, len(rank_order) + 0.85)
    ax1.set_xticks(range(1, len(rank_order) + 1))
    ax1.set_xlabel("Average Rank (Lower is Better)")
    ax1.set_ylabel("")
    ax1.set_title("Mean Classifier Rank (1 = Best)", pad=24)

    # Annotate exact numeric rank values at bar tips
    for container in ax1.containers:
        for bar in container:
            w = float(bar.get_width())
            if np.isfinite(w) and w > 0:
                ax1.text(
                    w + 0.06,
                    bar.get_y() + bar.get_height() / 2.0,
                    f"{w:.2f}",
                    va="center",
                    ha="left",
                    fontsize=9.2,
                    color="#222222",
                )

    ax1.legend(
        title=None,
        bbox_to_anchor=(0.5, 1.02),
        loc="lower center",
        ncol=len(part_order),
        frameon=False,
        columnspacing=0.9,
        handletextpad=0.4,
    )

    # Right panel: Train vs. CV Validation vs. Test accuracy averaged across datasets (max split)
    max_part = df["partition"].max()
    sub80 = df[df["partition"] == max_part]
    part_lbl = str(sub80["partition_label"].iloc[0])
    melted = (
        sub80.groupby("clf_short", as_index=False)[
            ["train_acc_mean", "val_acc_mean", "test_acc_mean"]
        ]
        .mean()
        .rename(
            columns={
                "train_acc_mean": "Train",
                "val_acc_mean": "CV Val",
                "test_acc_mean": "Test",
            }
        )
        .melt(id_vars="clf_short", var_name="Eval", value_name="Accuracy")
    )
    sns.barplot(
        data=melted,
        x="clf_short",
        y="Accuracy",
        hue="Eval",
        order=rank_order,
        hue_order=["Train", "CV Val", "Test"],
        palette=eval_palette,
        ax=ax2,
    )
    ymin = max(0.45, float(melted["Accuracy"].min()) - 0.05)
    ax2.set_ylim(ymin, 1.01)
    ax2.set_title(f"Train vs. CV Val vs. Test ({part_lbl})", pad=24)
    ax2.set_xlabel("")
    ax2.set_ylabel("Mean Accuracy")
    ax2.set_xticks(range(len(rank_keys)))
    ax2.set_xticklabels([_abbrev_clf(k) for k in rank_keys], rotation=0, ha="center")
    ax2.legend(
        title=None,
        bbox_to_anchor=(0.5, 1.02),
        loc="lower center",
        ncol=3,
        frameon=False,
        columnspacing=0.9,
        handletextpad=0.4,
    )

    fig.tight_layout()
    _save_figure(fig, "fig3_classifier_rankings", out_dirs)


# ---------------------------------------------------------------------------
# Figure 4: 2D Hyperparameter Heatmaps (Clean Ticks, Logical Sort, Min Span)
# ---------------------------------------------------------------------------
def plot_2d_hyperparam_heatmaps(cv_df: pd.DataFrame, out_dirs: list[Path]) -> None:
    """Fig 4: 2D inner-CV validation accuracy heatmaps for multi-parameter classifiers."""
    candidate_specs = [
        ("svm_rbf", [("param_C", "param_gamma")]),
        ("xgboost", [("param_max_depth", "param_learning_rate"), ("param_n_estimators", "param_max_depth")]),
        ("random_forest", [("param_n_estimators", "param_max_features")]),
        ("knn", [("param_n_neighbors", "param_weights"), ("param_n_neighbors", "param_p")]),
        ("mlp", [("param_hidden_layer_sizes", "param_alpha")]),
    ]
    max_part = cv_df["partition"].max()
    # Prefer Adult as reference dataset if present, else first dataset
    ref_ds = "adult" if (cv_df["dataset"] == "adult").any() else cv_df["dataset"].iloc[0]
    sub_base = cv_df[(cv_df["dataset"] == ref_ds) & (cv_df["partition"] == max_part)]

    available: list[tuple[str, str, str, str]] = []
    for clf_k, pairs in candidate_specs:
        if clf_k not in sub_base["classifier"].values:
            continue
        csub = sub_base[sub_base["classifier"] == clf_k]
        clf_short = _short_clf(clf_k, str(csub["classifier_display"].iloc[0]))
        for px, py in pairs:
            if px in csub.columns and py in csub.columns and csub[px].dropna().nunique() > 1 and csub[py].dropna().nunique() > 1:
                available.append(
                    (clf_k, px, py, f"{clf_short}: {px.replace('param_', '')} vs. {py.replace('param_', '')}")
                )
                break
    if not available:
        return

    ncols = min(2, len(available))
    nrows = int(np.ceil(len(available) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.1 * ncols, 3.15 * nrows))
    axes_flat = np.atleast_1d(axes).ravel()

    pretty_param = {
        "param_C": "Regularization C",
        "param_gamma": "Kernel Gamma",
        "param_max_depth": "Max Depth",
        "param_learning_rate": "Learning Rate",
        "param_n_estimators": "Trees (T)",
        "param_max_features": "Max Features",
        "param_n_neighbors": "Neighbors (k)",
        "param_weights": "Weights",
        "param_p": "Minkowski p",
    }

    seed_col = "seed" if "seed" in sub_base.columns else "trial"

    for ax, (clf_k, px, py, title) in zip(axes_flat, available):
        sub = sub_base[sub_base["classifier"] == clf_k].copy()
        # Optimal-slice profile across nuisance params per seed, then mean across seeds
        per_seed = (
            sub.groupby([seed_col, px, py], as_index=False)["mean_val_score"]
            .max()
        )
        piv = (
            per_seed.groupby([px, py], as_index=False)["mean_val_score"]
            .mean()
            .pivot(index=px, columns=py, values="mean_val_score")
        )

        # Sort axes logically and format tick labels cleanly
        sorted_rows = _sort_param_values(px, list(piv.index))
        sorted_cols = _sort_param_values(py, list(piv.columns))
        piv = piv.reindex(index=sorted_rows, columns=sorted_cols)
        piv.index = [_format_param_value(v) for v in piv.index]
        piv.columns = [_format_param_value(v) for v in piv.columns]

        # Prevent misleading colorbars on flat plateaus: enforce minimum span of 0.06
        vals = piv.to_numpy(dtype=float)
        data_min = float(np.nanmin(vals))
        data_max = float(np.nanmax(vals))
        if (data_max - data_min) < 0.06:
            mid = 0.5 * (data_min + data_max)
            vmin = max(0.0, mid - 0.03)
            vmax = min(1.0, vmin + 0.06)
            vmin = max(0.0, vmax - 0.06)
        else:
            vmin, vmax = data_min, data_max

        sns.heatmap(
            piv,
            ax=ax,
            annot=True,
            fmt=".3f",
            cmap="viridis",
            vmin=vmin,
            vmax=vmax,
            linewidths=0.5,
            linecolor="white",
            annot_kws={"size": 9.5},
        )
        ax.set_title(f"{_short_clf(clf_k)}", pad=6)
        ax.set_xlabel(pretty_param.get(py, py.replace("param_", "")))
        ax.set_ylabel(pretty_param.get(px, px.replace("param_", "")))
        ax.tick_params(axis="x", rotation=0)
        ax.tick_params(axis="y", rotation=0)

    for extra_ax in axes_flat[len(available) :]:
        extra_ax.set_visible(False)

    fig.tight_layout()
    _save_figure(fig, "fig4_hyperparam_heatmaps", out_dirs)


# ---------------------------------------------------------------------------
# Figure 5: 1D Bias-Variance Curves (Optimal-Slice Profile, Categorical RF Bars)
# ---------------------------------------------------------------------------
def plot_1d_bias_variance_curves(cv_df: pd.DataFrame, out_dirs: list[Path]) -> None:
    """Fig 5: 1D Train vs. CV Validation optimal-slice sensitivity curves."""
    curve_specs = [
        ("svm_rbf", "param_C", True, "SVM (RBF)"),
        ("logistic_regression", "param_C", True, "Logistic Reg."),
        ("knn", "param_n_neighbors", True, "KNN"),
        ("xgboost", "param_max_depth", False, "XGBoost"),
        ("random_forest", "param_max_features", False, "Random Forest"),
        ("mlp", "param_alpha", True, "MLP"),
    ]
    max_part = cv_df["partition"].max()
    ref_ds = "adult" if (cv_df["dataset"] == "adult").any() else cv_df["dataset"].iloc[0]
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
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.78 * ncols, 2.75 * nrows))
    axes_flat = np.atleast_1d(axes).ravel()

    pretty_x = {
        "param_C": "Regularization C",
        "param_n_neighbors": "Neighbors (k)",
        "param_max_depth": "Max Depth",
        "param_max_features": "Max Features",
        "param_alpha": "Weight Decay",
    }

    seed_col = "seed" if "seed" in sub_base.columns else "trial"
    train_color = "#0072B2"
    val_color = "#D55E00"

    for idx, (ax, (clf_k, pcol, log_x, title)) in enumerate(zip(axes_flat, valid)):
        csub = sub_base[sub_base["classifier"] == clf_k].copy()
        csub = csub.dropna(subset=[pcol, "mean_val_score", "mean_train_score"])

        num_vals = pd.to_numeric(csub[pcol], errors="coerce")
        is_numeric = bool(num_vals.notna().all())
        csub["_x"] = num_vals if is_numeric else csub[pcol].astype(str).str.strip()

        # Optimal-slice profile: per (seed, _x), select the winning nuisance config by max mean_val_score
        best_idx = csub.groupby([seed_col, "_x"])["mean_val_score"].idxmax()
        opt_rows = csub.loc[best_idx].copy()

        agg = opt_rows.groupby("_x", as_index=False).agg(
            train_mean=("mean_train_score", "mean"),
            train_std=("mean_train_score", "std"),
            val_mean=("mean_val_score", "mean"),
            val_std=("mean_val_score", "std"),
        )
        agg["train_std"] = agg["train_std"].fillna(0.0)
        agg["val_std"] = agg["val_std"].fillna(0.0)

        if is_numeric:
            agg = agg.sort_values("_x")
            x_vals = agg["_x"].to_numpy(dtype=float)
            # Use evenly spaced ordinal positions for KNN k so 61 and 81 never collide
            use_ordinal = pcol == "param_n_neighbors"
            plot_x = np.arange(len(x_vals), dtype=float) if use_ordinal else x_vals
            ax.plot(plot_x, agg["train_mean"], "--o", color=train_color, linewidth=1.7, markersize=4.8, label="CV Train")
            ax.fill_between(
                plot_x,
                np.maximum(0.0, agg["train_mean"] - agg["train_std"]),
                np.minimum(1.0, agg["train_mean"] + agg["train_std"]),
                color=train_color,
                alpha=0.10,
            )
            ax.plot(plot_x, agg["val_mean"], "-s", color=val_color, linewidth=1.8, markersize=4.8, label="CV Validation")
            ax.fill_between(
                plot_x,
                np.maximum(0.0, agg["val_mean"] - agg["val_std"]),
                np.minimum(1.0, agg["val_mean"] + agg["val_std"]),
                color=val_color,
                alpha=0.18,
            )
            if use_ordinal:
                ax.set_xticks(plot_x)
                ax.set_xticklabels([_format_param_value(v) for v in x_vals], fontsize=9.2)
            elif log_x and np.all(x_vals > 0):
                ax.set_xscale("log")
            else:
                ax.set_xticks(x_vals)
                ax.set_xticklabels([_format_param_value(v) for v in x_vals], fontsize=9.8)
        else:
            # Categorical parameter (e.g., RF max_features): logical sort + discrete error bars (no line)
            sorted_cats = _sort_param_values(pcol, list(agg["_x"]))
            agg = agg.set_index("_x").reindex(sorted_cats).reset_index()
            xpos = np.arange(len(agg), dtype=float)
            ax.errorbar(
                xpos - 0.12,
                agg["train_mean"],
                yerr=agg["train_std"],
                fmt="o",
                color=train_color,
                markersize=5.2,
                capsize=3.0,
                elinewidth=1.1,
                label="CV Train",
            )
            ax.errorbar(
                xpos + 0.12,
                agg["val_mean"],
                yerr=agg["val_std"],
                fmt="s",
                color=val_color,
                markersize=5.2,
                capsize=3.0,
                elinewidth=1.1,
                label="CV Validation",
            )
            ax.set_xticks(xpos)
            ax.set_xticklabels([_format_param_value(v) for v in agg["_x"]], rotation=0)
            ax.set_xlim(-0.5, len(agg) - 0.5)

        ax.set_title(title, pad=5)
        ax.set_xlabel(pretty_x.get(pcol, pcol.replace("param_", "")))
        ax.set_ylabel("Accuracy" if idx % ncols == 0 else "")

    h_train = mlines.Line2D([], [], color=train_color, linestyle="--", marker="o", markersize=5.5, linewidth=1.8)
    h_val = mlines.Line2D([], [], color=val_color, linestyle="-", marker="s", markersize=5.5, linewidth=1.9)
    legend_labels_bv = [
        "CV Train\n(optimal slice, ±1 SD)",
        "CV Validation\n(optimal slice, ±1 SD)",
    ]
    if len(valid) < len(axes_flat):
        leg_ax = axes_flat[len(valid)]
        leg_ax.axis("off")
        leg_ax.legend(
            [h_train, h_val],
            legend_labels_bv,
            loc="center",
            frameon=True,
            framealpha=0.9,
            fontsize=10.5,
            labelspacing=1.0,
        )
        for extra_ax in axes_flat[len(valid) + 1 :]:
            extra_ax.set_visible(False)
        fig.tight_layout()
    else:
        fig.legend(
            [h_train, h_val],
            ["CV Train (optimal slice, ±1 SD)", "CV Validation (optimal slice, ±1 SD)"],
            loc="upper center",
            bbox_to_anchor=(0.5, 1.03),
            ncol=2,
            frameon=False,
        )
        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    _save_figure(fig, "fig5_bias_variance_curves", out_dirs)


# ---------------------------------------------------------------------------
# Figure 6: Accuracy vs. Computational Cost
# ---------------------------------------------------------------------------
def plot_accuracy_vs_runtime(summary_df: pd.DataFrame, out_dirs: list[Path]) -> None:
    """Fig 6: Pareto trade-off between CV runtime (per-config if present) and test accuracy."""
    max_part = summary_df["partition"].max()
    sub = summary_df[summary_df["partition"] == max_part].copy()
    part_lbl = str(sub["partition_label"].iloc[0])

    sub["Classifier"] = [_short_clf(c, d) for c, d in zip(sub["classifier"], sub["classifier_display"])]
    sub["Dataset"] = [_short_ds(c, d) for c, d in zip(sub["dataset"], sub["dataset_display"])]

    sec_cfg_col = _first_col(sub, ["sec_per_config_mean", "sec_per_config"])
    time_col = sec_cfg_col or _first_col(sub, ["fit_cv_sec_mean", "elapsed_sec_mean"])
    if time_col is None:
        return

    rank_order = [_short_clf(c) for c in _get_rank_order(summary_df)]
    palette = {c: _clf_color(c, i) for i, c in enumerate(rank_order)}
    ds_list = list(dict.fromkeys(sub["Dataset"]))
    markers = {d: DATASET_MARKERS.get(d, _FALLBACK_MARKERS[i % len(_FALLBACK_MARKERS)]) for i, d in enumerate(ds_list)}

    fig, ax = plt.subplots(figsize=(7.0, 3.85))
    # Draw subtle within-dataset Pareto frontier curves (non-dominated points)
    for d_idx, ds_name in enumerate(ds_list):
        dsub = sub[sub["Dataset"] == ds_name].sort_values(time_col)
        pareto_pts = []
        best_acc = -1.0
        for _, r in dsub.iterrows():
            if float(r["test_acc_mean"]) > best_acc + 1e-9:
                pareto_pts.append((float(r[time_col]), float(r["test_acc_mean"])))
                best_acc = float(r["test_acc_mean"])
        if len(pareto_pts) >= 2:
            px, py = zip(*pareto_pts)
            ax.plot(px, py, linestyle="--", color="#888888", linewidth=1.0, alpha=0.65, zorder=1)

    for c_idx, clf_name in enumerate(rank_order):
        csub = sub[sub["Classifier"] == clf_name]
        color = palette[clf_name]
        for d_idx, ds_name in enumerate(ds_list):
            pt = csub[csub["Dataset"] == ds_name]
            if pt.empty:
                continue
            ax.scatter(
                pt[time_col],
                pt["test_acc_mean"],
                color=color,
                marker=markers[ds_name],
                s=85,
                edgecolor="white",
                linewidth=0.7,
                alpha=0.92,
                zorder=3,
            )

    ax.set_xscale("log")
    if sec_cfg_col is not None:
        ax.set_xlabel("Mean 5-Fold CV Time per Config (s, log scale)")
    else:
        ax.set_xlabel("Mean 5-Fold CV + Fit Time per Trial (s, log scale)")
    ax.set_ylabel("Mean Test Accuracy")

    # Clean separated legends with neutral dark-gray markers for datasets
    clf_handles = [
        mlines.Line2D([], [], color=palette[c], marker="o", linestyle="none", markersize=7.0, label=c)
        for c in rank_order
    ]
    ds_handles = [
        mlines.Line2D([], [], color="#333333", marker=markers[d], linestyle="none", markersize=7.0, label=d)
        for d in ds_list
    ]
    ds_handles.append(mlines.Line2D([], [], color="#888888", linestyle="--", linewidth=1.1, label="Pareto frontier"))

    leg1 = ax.legend(
        handles=clf_handles,
        title="Classifier",
        bbox_to_anchor=(1.02, 1.0),
        loc="upper left",
        frameon=True,
        framealpha=0.92,
    )
    ax.add_artist(leg1)
    ax.legend(
        handles=ds_handles,
        title="Dataset",
        bbox_to_anchor=(1.02, 0.44),
        loc="upper left",
        frameon=True,
        framealpha=0.92,
    )
    fig.tight_layout()
    _save_figure(fig, "fig6_accuracy_vs_runtime", out_dirs)


# ---------------------------------------------------------------------------
# Figure 7: Runtime Scaling (Total CV Time & Per-Config CV Time vs. n_train)
# ---------------------------------------------------------------------------
def _estimate_legacy_n_train(summary_df: pd.DataFrame) -> pd.Series:
    """Fallback n_train estimator when running on legacy CSVs lacking n_train_effective."""
    dataset_full_n = {"student": 649, "wine_quality": 6497, "spambase": 4601, "adult": 48842}
    is_balanced_5k = (summary_df["dataset"] == "adult").any() and (
        summary_df.loc[(summary_df["dataset"] == "adult") & (summary_df["partition"] == 0.8), "elapsed_sec_mean"].max() < 65.0
    )
    n_map = {"student": 602, "wine_quality": 4768, "spambase": 3626, "adult": 5000} if is_balanced_5k else dataset_full_n

    def _calc(row: pd.Series) -> int:
        n_tr = int(round(n_map.get(str(row["dataset"]), 1000) * float(row["partition"])))
        if not is_balanced_5k and str(row["classifier"]) == "svm_rbf":
            n_tr = min(n_tr, 10000)
        return n_tr

    return summary_df.apply(_calc, axis=1)


def _draw_dataset_bands(ax: plt.Axes, sub: pd.DataFrame) -> None:
    """Draw vertical shaded bands & top labels separating dataset n_train clusters."""
    ds_spans: list[tuple[float, float, str]] = []
    for ds_key in dict.fromkeys(sub["dataset"]):
        ds_sub = sub[sub["dataset"] == ds_key]
        ds_spans.append(
            (float(ds_sub["n_train"].min()), float(ds_sub["n_train"].max()), _short_ds(ds_key))
        )
    ds_spans.sort(key=lambda t: t[0])

    # Merge overlapping spans into clean labeled clusters so band labels never collide
    clusters: list[tuple[float, float, list[str]]] = []
    for lo, hi, name in ds_spans:
        if clusters and lo <= clusters[-1][1] * 1.08:
            prev_lo, prev_hi, prev_names = clusters[-1]
            clusters[-1] = (min(prev_lo, lo), max(prev_hi, hi), prev_names + [name])
        else:
            clusters.append((lo, hi, [name]))

    band_colors = ["#f0f4f8", "#f7f3eb", "#eef5f0", "#f4eff7"]
    ylim = ax.get_ylim()
    for b_idx, (lo, hi, names) in enumerate(clusters):
        pad_lo = lo * 0.88
        pad_hi = hi * 1.14
        ax.axvspan(pad_lo, pad_hi, color=band_colors[b_idx % len(band_colors)], alpha=0.65, zorder=0)
        geom_mid = np.sqrt(lo * hi)
        label = " / ".join(names)
        ax.text(
            geom_mid,
            ylim[1] * 0.92,
            label,
            ha="center",
            va="top",
            fontsize=7.6,
            color="#444444",
            fontweight="bold",
            bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": "none", "alpha": 0.78},
            zorder=4,
        )


def plot_runtime_scaling(summary_df: pd.DataFrame, out_dirs: list[Path]) -> None:
    """Fig 7: 2x2 per-dataset log-log per-config CV runtime scaling vs. n_train_effective."""
    sub = summary_df.copy()
    sub["clf_short"] = [_short_clf(c, d) for c, d in zip(sub["classifier"], sub["classifier_display"])]
    sub["ds_short"] = [_short_ds(c, d) for c, d in zip(sub["dataset"], sub["dataset_display"])]

    ntr_col = _first_col(sub, ["n_train_effective_mean", "n_train_effective"])
    if ntr_col is not None:
        sub["n_train"] = pd.to_numeric(sub[ntr_col], errors="coerce")
    else:
        sub["n_train"] = _estimate_legacy_n_train(sub)

    cfg_col = _first_col(sub, ["sec_per_config_mean", "sec_per_config"])
    ycol = cfg_col or _first_col(sub, ["fit_cv_sec_mean", "elapsed_sec_mean", "fit_cv_sec", "elapsed_sec"])
    if ycol is None:
        return

    rank_order = [_short_clf(c) for c in _get_rank_order(sub)]
    ds_keys = list(dict.fromkeys(sub["dataset"]))
    dim_map = {"student": "d=56", "wine_quality": "d=11", "spambase": "d=57", "adult": "d=105"}

    ncols = 2 if len(ds_keys) > 1 else 1
    nrows = int(np.ceil(len(ds_keys) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(7.6, 2.75 * nrows), sharey=True)
    axes_flat = np.atleast_1d(axes).ravel()

    ylabel = "Per-Config CV Time (s/cfg)" if cfg_col is not None else "5-Fold CV Time (s)"
    for idx, (ds_key, ax) in enumerate(zip(ds_keys, axes_flat)):
        dsub_all = sub[sub["dataset"] == ds_key]
        for c_idx, clf_short in enumerate(rank_order):
            csub = dsub_all[dsub_all["clf_short"] == clf_short].sort_values("n_train")
            if csub.empty:
                continue
            ax.plot(
                csub["n_train"],
                csub[ycol],
                color=_clf_color(clf_short, c_idx),
                marker=_clf_marker(clf_short, c_idx),
                linewidth=1.8,
                markersize=5.6,
                label=clf_short,
                zorder=3,
            )

        ax.set_xscale("log")
        ax.set_yscale("log")
        x_ticks = sorted(dsub_all["n_train"].unique())
        ax.set_xticks(x_ticks)
        ax.set_xticklabels([f"{int(round(x)):,}" for x in x_ticks], fontsize=9.8)
        ax.xaxis.set_minor_locator(plt.NullLocator())

        dim_tag = f" ({dim_map[ds_key]})" if ds_key in dim_map else ""
        ax.set_title(f"{_short_ds(ds_key)}{dim_tag}", pad=5)
        if idx % ncols == 0:
            ax.set_ylabel(ylabel)
        if idx // ncols == nrows - 1:
            ax.set_xlabel("Effective Training Size $n_{\\mathrm{tr}}$ (log scale)")

    for extra_ax in axes_flat[len(ds_keys) :]:
        extra_ax.set_visible(False)

    clf_handles = [
        mlines.Line2D([], [], color=_clf_color(c, i), marker=_clf_marker(c, i), linewidth=1.8, markersize=5.6, label=c)
        for i, c in enumerate(rank_order)
    ]
    fig.legend(
        handles=clf_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.04),
        ncol=min(len(clf_handles), 5),
        frameon=False,
        columnspacing=1.0,
        handletextpad=0.45,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    _save_figure(fig, "fig7_runtime_scaling", out_dirs)


# ---------------------------------------------------------------------------
# Publication LaTeX, Markdown, and CSV Tables (NO \resizebox!)
# ---------------------------------------------------------------------------
def _abbreviate_params(params_json: str) -> str:
    """Shorten JSON hyperparameter string for compact Appendix LaTeX tables."""
    try:
        d = json.loads(params_json)
    except Exception:
        return str(params_json)
    renames = {
        "max_features": "nf",
        "min_samples_leaf": "ml",
        "n_estimators": "T",
        "learning_rate": "lr",
        "max_depth": "d",
        "subsample": "sub",
        "hidden_layer_sizes": "hls",
        "learning_rate_init": "lr",
        "n_neighbors": "k",
        "weights": "w",
        "l1_ratio": "l1",
        "gamma": "g",
    }
    parts = []
    for k, v in d.items():
        sk = renames.get(k, k)
        if sk == "w" and isinstance(v, str):
            v = v[0]
        elif isinstance(v, list):
            v = "[" + ",".join(str(x) for x in v) + "]"
        elif isinstance(v, float) and v.is_integer():
            v = int(v)
        parts.append(f"{sk}={v}")
    return ", ".join(parts)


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
    """Export CSV, Markdown, and NeurIPS booktabs/longtable LaTeX tables (NO \\resizebox)."""
    tables_dir.mkdir(parents=True, exist_ok=True)

    # 1. Clean CSV + Markdown full summary
    summary_df.to_csv(tables_dir / "table_full_summary.csv", index=False)

    sec_cfg_col = _first_col(summary_df, ["sec_per_config_mean", "sec_per_config"])
    agr_col = _first_col(summary_df, ["param_agreement"])
    maj_col = _first_col(summary_df, ["majority_baseline", "majority_baseline_mean"])

    md_lines = [
        "| Split | Dataset | Classifier | Train Acc | CV Val Acc | Test Acc | Test F1 | Rank | Best Params |",
        "| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for _, r in summary_df.sort_values(["partition", "dataset", "rank_test"]).iterrows():
        agr_tag = f" ({r[agr_col]})" if agr_col and pd.notna(r.get(agr_col)) else ""
        md_lines.append(
            f"| {r['partition_label']} | {_short_ds(r['dataset'], r['dataset_display'])} | "
            f"{_short_clf(r['classifier'], r['classifier_display'])} | "
            f"{r['train_acc_mean']:.4f}±{r['train_acc_std']:.4f} | "
            f"{r['val_acc_mean']:.4f}±{r['val_acc_std']:.4f} | "
            f"{r['test_acc_mean']:.4f}±{r['test_acc_std']:.4f} | "
            f"{r['test_f1_mean']:.4f}±{r['test_f1_std']:.4f} | "
            f"{r['rank_test']:.1f} | `{r['modal_best_params']}`{agr_tag} |"
        )
    (tables_dir / "table_full_summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    datasets = list(dict.fromkeys(summary_df["dataset"]))
    ds_labels = {d: _short_ds(d, str(summary_df[summary_df["dataset"] == d]["dataset_display"].iloc[0])) for d in datasets}
    classifiers = _get_rank_order(summary_df)
    clf_labels = {
        c: _short_clf(c, str(summary_df[summary_df["classifier"] == c]["classifier_display"].iloc[0]))
        for c in classifiers
    }
    partitions = sorted(summary_df["partition"].unique())

    # 2. Standalone NeurIPS booktabs LaTeX table: Test Accuracy (Mean +/- Std)
    col_spec = "ll" + "c" * len(datasets)
    tex = [
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption{Mean test classification accuracy ($\\pm$ SD across trials) across train/test partitions and UCI datasets. Best classifier per dataset and split is shown in \\textbf{bold}.}",
        "\\label{tab:test_accuracy}",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{4pt}",
        f"\\begin{{tabular}}{{{col_spec}}}",
        "\\toprule",
        "Split & Classifier & " + " & ".join(_escape_latex(ds_labels[d]) for d in datasets) + " \\\\",
        "\\midrule",
    ]
    for p_idx, part in enumerate(partitions):
        psub = summary_df[summary_df["partition"] == part]
        part_lbl = str(psub["partition_label"].iloc[0])
        best_by_ds = {d: float(psub[psub["dataset"] == d]["test_acc_mean"].max()) for d in datasets}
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
                    if np.isclose(m, best_by_ds[d], atol=1e-6):
                        row_cells.append(f"\\textbf{{{m:.4f}}} $\\pm$ {s:.4f}")
                    else:
                        row_cells.append(f"{m:.4f} $\\pm$ {s:.4f}")
            tex.append(" & ".join(row_cells) + " \\\\")
        if p_idx < len(partitions) - 1:
            tex.append("\\midrule")
    tex.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])
    (tables_dir / "table_test_accuracy.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")

    # 2b. Compact side-by-side Train & Test Accuracy numeric table (NO \resizebox, fits NeurIPS width!)
    tt_col_spec = "ll" + "cc" * len(datasets)
    header_groups = " & ".join(
        f"\\multicolumn{{2}}{{c}}{{{_escape_latex(ds_labels[d])}}}" for d in datasets
    )
    cmidrules = " ".join(
        f"\\cmidrule(lr){{{3 + 2 * i}-{4 + 2 * i}}}" for i in range(len(datasets))
    )
    sub_headers = " & ".join("Train & Test" for _ in datasets)
    tt_tex = [
        "\\begingroup",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{3.4pt}",
        f"\\begin{{tabular}}{{{tt_col_spec}}}",
        "\\toprule",
        f"Split & Classifier & {header_groups} \\\\",
        cmidrules,
        f" & & {sub_headers} \\\\",
        "\\midrule",
    ]
    for p_idx, part in enumerate(partitions):
        psub = summary_df[summary_df["partition"] == part]
        part_lbl = str(psub["partition_label"].iloc[0])
        best_by_ds = {d: float(psub[psub["dataset"] == d]["test_acc_mean"].max()) for d in datasets}
        for c_idx, clf_k in enumerate(classifiers):
            split_cell = _escape_latex(part_lbl) if c_idx == 0 else ""
            row_cells = [split_cell, _escape_latex(clf_labels[clf_k])]
            for d in datasets:
                match = psub[(psub["dataset"] == d) & (psub["classifier"] == clf_k)]
                if match.empty:
                    row_cells.extend(["--", "--"])
                else:
                    tr = float(match["train_acc_mean"].iloc[0])
                    te = float(match["test_acc_mean"].iloc[0])
                    te_str = f"\\textbf{{{te:.4f}}}" if np.isclose(te, best_by_ds[d], atol=1e-6) else f"{te:.4f}"
                    row_cells.extend([f"{tr:.4f}", te_str])
            tt_tex.append(" & ".join(row_cells) + " \\\\")
        if p_idx < len(partitions) - 1:
            tt_tex.append("\\midrule")

    # Majority Baseline row at bottom when available
    if maj_col is not None:
        tt_tex.append("\\midrule")
        maj_cells = ["", "\\textit{Majority Baseline}"]
        for d in datasets:
            m_vals = summary_df.loc[summary_df["dataset"] == d, maj_col].dropna()
            if m_vals.empty:
                maj_cells.append("\\multicolumn{2}{c}{--}")
            else:
                maj_cells.append(f"\\multicolumn{{2}}{{c}}{{\\textit{{{float(m_vals.mean()):.4f}}}}}")
        tt_tex.append(" & ".join(maj_cells) + " \\\\")

    tt_tex.extend(["\\bottomrule", "\\end{tabular}", "\\endgroup"])
    (tables_dir / "table_train_test_numeric.tex").write_text("\n".join(tt_tex) + "\n", encoding="utf-8")

    # 3. Publication-grade Appendix longtable (NO \resizebox!, fits cleanly without orphan spill)
    time_hdr = "s/cfg" if sec_cfg_col is not None else "Time(s)"
    time_col_app = sec_cfg_col or _first_col(summary_df, ["fit_cv_sec_mean", "elapsed_sec_mean"])
    is_balanced = "balanced" in str(tables_dir).lower()
    lt_caption = (
        "Complete Experiment~2 (balanced 50/50) cross-validation metrics, per-config runtime, and modal hyperparameters. Bold test accuracy marks the winner per dataset and split."
        if is_balanced
        else "Complete Experiment~1 (natural priors) cross-validation metrics, per-config runtime, and modal hyperparameters. Bold test accuracy marks the winner per dataset and split."
    )
    lt_label = "tab:appendix_exp2" if is_balanced else "tab:appendix_exp1"

    if agr_col is not None:
        lt_spec = "lllccccccc>{\\raggedright\\arraybackslash}p{0.28\\textwidth}"
        lt_header = (
            f"Split & Dataset & Clf. & Train & Val & Test $\\pm$ SD & F1 & AUC & "
            f"{time_hdr} & Agr. & Modal Hyperparameters \\\\"
        )
        n_cols = 11
    else:
        lt_spec = "lllcccccc>{\\raggedright\\arraybackslash}p{0.28\\textwidth}"
        lt_header = (
            f"Split & Dataset & Clf. & Train & Val & Test $\\pm$ SD & F1 & AUC & "
            f"{time_hdr} & Modal Hyperparameters \\\\"
        )
        n_cols = 10

    app_tex = [
        "\\begingroup",
        "\\scriptsize",
        "\\renewcommand{\\arraystretch}{0.92}",
        "\\setlength{\\tabcolsep}{2.1pt}",
        f"\\begin{{longtable}}{{{lt_spec}}}",
        f"\\caption{{{lt_caption}}}\\label{{{lt_label}}} \\\\",
        "\\toprule",
        lt_header,
        "\\midrule",
        "\\endfirsthead",
        f"\\multicolumn{{{n_cols}}}{{l}}{{\\textit{{Table \\thetable\\ (continued)}}}} \\\\",
        "\\toprule",
        lt_header,
        "\\midrule",
        "\\endhead",
        "\\midrule",
        f"\\multicolumn{{{n_cols}}}{{r}}{{\\textit{{Continued on next page}}}} \\\\",
        "\\endfoot",
        "\\bottomrule",
        "\\endlastfoot",
    ]

    for p_idx, part in enumerate(partitions):
        psub = summary_df[summary_df["partition"] == part].copy()
        ds_rank = {d: i for i, d in enumerate(datasets)}
        clf_rank = {c: i for i, c in enumerate(classifiers)}
        psub["_ds_ord"] = psub["dataset"].map(ds_rank).fillna(99)
        psub["_clf_ord"] = psub["classifier"].map(clf_rank).fillna(99)
        psub = psub.sort_values(["_ds_ord", "_clf_ord"])
        best_by_ds = {d: float(psub[psub["dataset"] == d]["test_acc_mean"].max()) for d in datasets}

        prev_part_shown = False
        prev_ds = None
        for _, r in psub.iterrows():
            cur_ds = str(r["dataset"])
            if prev_ds is not None and cur_ds != prev_ds:
                app_tex.append("\\addlinespace[1.5pt]")
            params_short = _escape_latex(_abbreviate_params(str(r["modal_best_params"])))
            ds_label_raw = ds_labels.get(cur_ds, str(r["dataset_display"]))
            if ds_label_raw == "Spambase":
                ds_label_raw = "Spam"
            ds_s = _escape_latex(ds_label_raw) if cur_ds != prev_ds else ""
            split_s = _escape_latex(r["partition_label"]) if not prev_part_shown else ""
            prev_part_shown = True
            prev_ds = cur_ds

            clf_s = _escape_latex(_abbrev_clf(str(r["classifier"]), str(r["classifier_display"])))
            t_val = float(r[time_col_app]) if time_col_app and pd.notna(r.get(time_col_app)) else 0.0
            t_str = f"{t_val:.2f}" if sec_cfg_col is not None else f"{t_val:.1f}"
            te_m = float(r["test_acc_mean"])
            te_s = float(r["test_acc_std"])
            if np.isclose(te_m, best_by_ds[cur_ds], atol=1e-6):
                te_cell = f"\\textbf{{{te_m:.4f}}}$\\pm${te_s:.4f}"
            else:
                te_cell = f"{te_m:.4f}$\\pm${te_s:.4f}"

            row_prefix = (
                f"{split_s} & {ds_s} & {clf_s} & "
                f"{r['train_acc_mean']:.4f} & {r['val_acc_mean']:.4f} & "
                f"{te_cell} & "
                f"{r['test_f1_mean']:.3f} & {r['test_roc_auc_mean']:.3f} & {t_str}"
            )
            if agr_col is not None:
                agr_raw = str(r[agr_col]) if pd.notna(r.get(agr_col)) else "--"
                agr_str = "1/3$^*$" if agr_raw == "1/3*" else _escape_latex(agr_raw)
                app_tex.append(f"{row_prefix} & {agr_str} & \\texttt{{{params_short}}} \\\\")
            else:
                app_tex.append(f"{row_prefix} & \\texttt{{{params_short}}} \\\\")
        if p_idx < len(partitions) - 1:
            app_tex.append("\\midrule")

    app_tex.extend(["\\end{longtable}", "\\endgroup"])
    (tables_dir / "table_train_val_test_appendix.tex").write_text(
        "\n".join(app_tex) + "\n", encoding="utf-8"
    )


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------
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
    plot_partition_learning_curves(raw_df, figure_dirs, summary_df=summary_df)
    plot_classifier_rankings_and_gaps(summary_df, figure_dirs)
    plot_accuracy_vs_runtime(summary_df, figure_dirs)
    plot_runtime_scaling(summary_df, figure_dirs)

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
