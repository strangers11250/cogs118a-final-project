# Empirical Supervised Learning Benchmark (COGS 118A)

Empirical evaluation of supervised binary classification algorithms across UCI Machine Learning Repository benchmarks, following and extending Caruana & Niculescu-Mizil (ICML 2006) and Caruana et al. (ICML 2008).

## Repository Guide

| Location | Contents |
| :--- | :--- |
| [`paper/`](paper/) | **Paper (NeurIPS 2023 LaTeX):** [`paper/main.tex`](paper/main.tex), [`paper/references.bib`](paper/references.bib), style file, and [`paper/figures/`](paper/figures/) (`balanced_5k/` for balanced figures) |
| [`src/`](src/) | **Implementation:** data loader, leak-free preprocessing pipelines, classifier factories, sanity checks, nested CV runner, and plotting |
| [`configs/`](configs/) | **Configurations:** [`experiment.yaml`](configs/experiment.yaml), [`hyperparameters.yaml`](configs/hyperparameters.yaml), [`datasets.yaml`](configs/datasets.yaml) (natural distribution), and [`datasets_balanced_5k.yaml`](configs/datasets_balanced_5k.yaml) (`50/50` balanced) |
| [`docs/`](docs/) | **Documentation:** [`vscode_latex_guide.md`](docs/vscode_latex_guide.md) (VS Code + LaTeX Workshop setup) |
| [`results/`](results/) | **Outputs:** full natural-distribution results in `results/` and `50/50` balanced (`N <= 5,000`) results in `results/balanced_5k/` (`raw_trials.csv`, `cv_grid_results.csv`, `summary_metrics.csv`, `tables/`, `figures/`) |
| [`tests/`](tests/) | **Tests:** configuration, target binarization, and plotting verification suite (`pytest`) |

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

Verify setup and run the pipeline:

```bash
pytest
python -m src.sanity_check
python -m src.run_experiments
python -m src.plot_results
```

## Switching Experiment Settings

Both dataset regimes can be switched directly by editing [`configs/experiment.yaml`](configs/experiment.yaml) (no CLI flags required), or overridden on the command line.

### Option A: Switch Directly in `configs/experiment.yaml`

- **Natural Imbalanced Full Benchmark** *(default; `adult >50K`, `student G3>=10`, `wine_quality >=7`, `svm_rbf` capped at `10,000` train rows)*:
  ```yaml
  testing: false
  datasets_config: "configs/datasets.yaml"
  results_dir: "results"
  paper_figures_dir: "paper/figures"
  balance_classes: false
  max_samples: null
  ```
- **Balanced 50/50 Benchmark (`N <= 5,000`)** *(`adult >50K`, `student G3>=12`, `wine_quality >=6`, exact `50/50` class balance)*:
  ```yaml
  testing: false
  datasets_config: "configs/datasets_balanced_5k.yaml"
  results_dir: "results/balanced_5k"
  paper_figures_dir: "paper/figures/balanced_5k"
  balance_classes: true
  max_samples: 5000
  ```
- **Fast Smoke Test Mode:** Set `testing: true` in `configs/experiment.yaml` to run a 3-fold compact grid capped at 2,500 rows.

Then run:
```bash
python -m src.run_experiments
python -m src.plot_results
```
*(Add `--fresh` to `src.run_experiments` if you want to overwrite existing checkpoints instead of resuming.)*

### Option B: CLI Override (Without Editing `experiment.yaml`)
```bash
python -m src.run_experiments \
  --datasets-config configs/datasets_balanced_5k.yaml \
  --results-dir results/balanced_5k \
  --balanced --max-samples 5000

python -m src.plot_results \
  --results-dir results/balanced_5k \
  --paper-figures-dir paper/figures/balanced_5k
```

## Paper (LaTeX) Build
Requires a TeX Live / TinyTeX distribution providing `latexmk`, `pdflatex`, `bibtex`, and `texcount`.

```bash
cd paper
latexmk -pdf -synctex=1 -interaction=nonstopmode -outdir=build main.tex
texcount -inc -nobib main.tex
```

For live PDF preview, auto-build on save, and SyncTeX navigation in **VS Code** (including Windows + WSL), see [`docs/vscode_latex_guide.md`](docs/vscode_latex_guide.md).
