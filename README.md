# Empirical Supervised Learning Benchmark (COGS 118A)

Empirical evaluation of supervised binary classification algorithms across UCI Machine Learning Repository benchmarks, following and extending Caruana & Niculescu-Mizil (ICML 2006) and Caruana et al. (ICML 2008).

## Repository Guide

| Location | Contents |
| :--- | :--- |
| [`paper/`](paper/) | **Paper (NeurIPS 2023 LaTeX):** [`paper/main.tex`](paper/main.tex), [`paper/references.bib`](paper/references.bib), style file, and [`paper/figures/`](paper/figures/) |
| [`src/`](src/) | **Implementation:** data loader, leak-free preprocessing pipelines, classifier factories, sanity checks, nested CV runner, and plotting |
| [`configs/`](configs/) | **Configurations:** [`experiment.yaml`](configs/experiment.yaml) (splits/seeds/CV), [`hyperparameters.yaml`](configs/hyperparameters.yaml) (search grids), and [`datasets.yaml`](configs/datasets.yaml) |
| [`docs/`](docs/) | **Documentation:** [`vscode_latex_guide.md`](docs/vscode_latex_guide.md) (VS Code + LaTeX Workshop setup) |
| [`results/`](results/) | **Outputs:** `raw_trials.csv`, `cv_grid_results.csv`, `summary_metrics.csv`, `tables/`, and `figures/` |
| [`tests/`](tests/) | **Tests:** configuration and pipeline verification suite (`pytest`) |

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

Verify setup and run the pipeline entrypoint:

```bash
pytest
python -m src.sanity_check
python -m src.run_experiments
python -m src.plot_results
```

### 2. Paper (LaTeX) Setup & Build
Requires a TeX Live / TinyTeX distribution providing `latexmk`, `pdflatex`, `bibtex`, and `texcount`.

Build `paper/build/main.pdf` from the command line:

```bash
cd paper
latexmk -pdf -synctex=1 -interaction=nonstopmode -outdir=build main.tex
texcount -inc -nobib main.tex
```

For live PDF preview, auto-build on save, and SyncTeX navigation in **VS Code** (including Windows + WSL), see [`docs/vscode_latex_guide.md`](docs/vscode_latex_guide.md).
