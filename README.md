# COGS 118A Final Project — Empirical Supervised Learning Benchmark

Development-ready codebase and **NeurIPS 2023** LaTeX paper repository for **UCSD COGS 118A (Fall 2026)**, replicating and extending the empirical supervised learning benchmark of Caruana & Niculescu-Mizil (ICML 2006) and Caruana et al. (ICML 2008).

## Quick Start

### 1. Open in VS Code from Windows (WSL Mode)
From WSL terminal:
```bash
cd /home/princejay139/local/cogs118a-final-project
code .
```
See [`docs/vscode_latex_guide.md`](docs/vscode_latex_guide.md) for full details on live PDF preview, auto-build on save, and SyncTeX jumping with **LaTeX Workshop**.

### 2. Activate Python Environment & Run Tests
```bash
source .venv/bin/activate
pytest
python -m src.run_experiments
```

### 3. Compile NeurIPS 2023 Paper via CLI
```bash
cd paper
~/.local/bin/latexmk -pdf -synctex=1 -interaction=nonstopmode -outdir=build main.tex
~/.local/bin/texcount -inc -nobib main.tex
```

## Project Layout

```text
cogs118a-final-project/
├── .env.example              # Template for local runtime env vars (N_JOBS, paths)
├── .vscode/                  # Preconfigured Python (.venv) & LaTeX Workshop settings for WSL
├── configs/
│   ├── experiment.yaml       # Partitions (20/80, 50/50, 80/20), 3 trial seeds, 5-fold CV settings
│   ├── hyperparameters.yaml  # Declarative hyperparameter search grids per classifier family
│   └── datasets.yaml         # UCI dataset IDs, links, and binary label mappings
├── data/                     # Local dataset cache (raw/ & processed/, gitignored)
├── docs/
│   ├── datasets.md           # Curated list of UCI datasets with direct links & binarization rules
│   └── vscode_latex_guide.md # Step-by-step Windows VS Code + WSL LaTeX editing guide
├── paper/
│   ├── main.tex              # Clean NeurIPS 2023 template (headers & packages only)
│   ├── neurips_2023.sty      # Official NeurIPS 2023 style file
│   ├── references.bib        # Pre-populated core benchmark bibliography
│   └── figures/              # Publication figures referenced by main.tex
├── results/                  # Experiment CSV logs, LaTeX tables, and generated plots
├── src/                      # Modular experiment pipeline (config, data_loader, models, CV, plots)
└── tests/                    # Pytest verification suite
```
