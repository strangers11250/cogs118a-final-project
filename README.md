# Empirical Supervised Learning Benchmark (COGS 118A)

Empirical evaluation of five supervised binary classification families (Random Forest, XGBoost, RBF-kernel SVM, Logistic Regression, and K-Nearest Neighbors) across four deduplicated UCI Machine Learning Repository benchmarks (Student Performance, Spambase, Adult, and Wine Quality), following and extending Caruana & Niculescu-Mizil (ICML 2006) and Caruana et al. (ICML 2008).

## Repository Guide

| Location | Contents |
| :--- | :--- |
| [`paper/`](paper/) | **Paper (NeurIPS 2023 LaTeX):** [`paper/main.tex`](paper/main.tex), [`paper/references.bib`](paper/references.bib), style file, and [`paper/figures/`](paper/figures/) (`v2_natural/` and `v2_balanced/`) |
| [`src/`](src/) | **Implementation:** deduplicating data loader (`"?"` $\to$ `NaN`), leak-free preprocessing pipelines, classifier factories, $n=100$ overfitting sanity check, repeated hold-out + inner 5-fold CV runner, reproducible statistical tests (`stats_tests.py`), and publication plotting |
| [`configs/`](configs/) | **Configurations:** [`experiment.yaml`](configs/experiment.yaml), [`hyperparameters.yaml`](configs/hyperparameters.yaml), [`datasets.yaml`](configs/datasets.yaml) (`v2_natural`), and [`datasets_balanced_5k.yaml`](configs/datasets_balanced_5k.yaml) (`v2_balanced`) |
| [`docs/`](docs/) | **Documentation:** [`vscode_latex_guide.md`](docs/vscode_latex_guide.md) (VS Code + LaTeX Workshop setup) |
| [`results/`](results/) | **Outputs:** V2 natural-distribution results in `results/v2_natural/` and V2 balanced 50/50 (`N <= 5,000`) results in `results/v2_balanced/` (`sanity_check.csv`, `raw_trials.csv`, `cv_grid_results.csv`, `summary_metrics.csv`, `stats_tests.csv`, `tables/`, `figures/`) |
| [`tests/`](tests/) | **Tests:** configuration, deduplication, missing-token normalization, target binarization, and plotting verification suite (`pytest`) |

## Setup

### 1. Python Environment
Requires Python 3.12+. From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```
*(With [`uv`](https://docs.astral.sh/uv/): `uv venv .venv && uv pip install -r requirements.txt`.)*

Verify setup, run the $20/20$ overfitting sanity check, and execute the pipeline:

```bash
pytest
python -m src.sanity_check --results-dir results/v2_natural
python -m src.run_experiments
python -m src.stats_tests --results-dir results/v2_natural
python -m src.plot_results
```

## Switching Experiment Presets (`v2_natural` vs. `v2_balanced`)

Both V2 benchmark presets can be switched directly in [`configs/experiment.yaml`](configs/experiment.yaml) or overridden via CLI flags.

### Option A: Switch Directly in `configs/experiment.yaml`

- **Experiment 1 — `v2_natural` (Default)** *(deduplicated natural priors: `adult >50K` capped at `5,000`, `student G3>=10`, `wine_quality >=7`, `spambase Class==1`)*:
  ```yaml
  testing: false
  datasets_config: "configs/datasets.yaml"
  results_dir: "results/v2_natural"
  paper_figures_dir: "paper/figures/v2_natural"
  balance_classes: false
  max_samples: null
  ```
- **Experiment 2 — `v2_balanced` (50/50 Control, `N <= 5,000`)** *(deduplicated exact `50/50` balance: `adult >50K` at `5,000`, `student G3>=12`, `wine_quality >=6`, `spambase Class==1`)*:
  ```yaml
  testing: false
  datasets_config: "configs/datasets_balanced_5k.yaml"
  results_dir: "results/v2_balanced"
  paper_figures_dir: "paper/figures/v2_balanced"
  balance_classes: true
  max_samples: 5000
  ```
- **Fast Smoke Test Mode:** Set `testing: true` in `configs/experiment.yaml` to run a 3-fold compact grid capped at 2,500 rows.

Then run:
```bash
python -m src.run_experiments
python -m src.plot_results
```
*(Pass `--fresh` to `src.run_experiments` to overwrite existing checkpoints instead of resuming.)*

### Option B: CLI Override (Without Editing `experiment.yaml`)
```bash
python -m src.run_experiments \
  --datasets-config configs/datasets_balanced_5k.yaml \
  --results-dir results/v2_balanced \
  --balanced --max-samples 5000

python -m src.stats_tests --results-dir results/v2_balanced

python -m src.plot_results \
  --results-dir results/v2_balanced \
  --paper-figures-dir paper/figures/v2_balanced
```

## Paper (LaTeX) Build
Requires a TeX Live / TinyTeX distribution providing `latexmk`, `pdflatex`, `bibtex`, and `texcount`.

```bash
cd paper
latexmk -g -pdf -synctex=1 -interaction=nonstopmode -file-line-error -outdir=build main.tex
texcount -inc -nobib main.tex
```

For live PDF preview, auto-build on save, and SyncTeX navigation in **VS Code**, see [`docs/vscode_latex_guide.md`](docs/vscode_latex_guide.md).
