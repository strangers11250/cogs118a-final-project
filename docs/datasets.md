# Curated UCI Dataset Guide for COGS 118A Final Project

All datasets below come from the official **UC Irvine Machine Learning Repository** (`https://archive.ics.uci.edu/`) and are pre-configured in [`configs/datasets.yaml`](../configs/datasets.yaml) so `src/data_loader.py` can fetch and cache them automatically via `ucimlrepo` (or load manually downloaded files from `data/raw/`).

## Recommended Core 4-Dataset Suite (10/10 Dataset Rubric + Bonus Tier)

Choosing **4 datasets** across varying sample sizes ($N$), feature types, and dimensionalities ($d$) directly satisfies the **10-point Dataset Challenge & Size** criterion, unlocks the **Bonus Points** scope ($\ge 4$ datasets), and bridges **Caruana & Niculescu-Mizil (ICML 2006)** with **Caruana et al. (ICML 2008)**.

| # | Dataset | UCI ID | Instances ($N$) | Features ($d$) | Feature Types | Difficulty & Regime | Binary Target Mapping | Links |
| :-: | :--- | :-: | :-: | :-: | :--- | :--- | :--- | :--- |
| **1** | **Adult (Census Income)** | `2` | 48,842 | 14 (~100 one-hot) | Mixed categorical + numeric, missing values | **Medium** (Used in ICML 2006 & Sample Report; ~24% positive) | `>50K` (`1`) vs. `<=50K` (`0`) | [UCI Page](https://archive.ics.uci.edu/dataset/2/adult) · [Direct ZIP](https://archive.ics.uci.edu/static/public/2/adult.zip) |
| **2** | **MAGIC Gamma Telescope** | `159` | 19,020 | 10 | Continuous | **Medium-Hard** (Strong nonlinear decision boundary; ~65% positive) | Gamma `'g'` (`1`) vs. Hadron `'h'` (`0`) | [UCI Page](https://archive.ics.uci.edu/dataset/159/magic+gamma+telescope) · [Direct ZIP](https://archive.ics.uci.edu/static/public/159/magic+gamma+telescope.zip) |
| **3** | **Spambase** | `94` | 4,601 | 57 | Continuous (skewed word/char frequencies) | **Easy-Medium** (Tests scaling sensitivity; ~39% positive) | Spam `1` vs. Non-spam `0` | [UCI Page](https://archive.ics.uci.edu/dataset/94/spambase) · [Direct ZIP](https://archive.ics.uci.edu/static/public/94/spambase.zip) |
| **4** | **Madelon** | `171` | 2,600 | 500 | Continuous (20 informative + 480 noise distractors) | **Hard / High-Dim** (Used in ICML 2008; 50% balanced; breaks naive KNN/unregularized models) | `+1` (`1`) vs. `-1` (`0`) | [UCI Page](https://archive.ics.uci.edu/dataset/171/madelon) · [Direct ZIP](https://archive.ics.uci.edu/static/public/171/madelon.zip) |

---

## Strong Alternative / Additional UCI Datasets (Also in ICML 2006 / 2008 or Sample Report)

If you want to swap a dataset or expand to 5–6 datasets, these are also pre-documented or easy to toggle in `configs/datasets.yaml`:

| Dataset | UCI ID | Instances ($N$) | Features ($d$) | Paper Connection | Binary Target Mapping | Links |
| :--- | :-: | :-: | :-: | :--- | :--- | :--- |
| **Letter Recognition** | `59` | 20,000 | 16 | **ICML 2006 (`LETTER.p1`, `LETTER.p2`)** & Sample Report | Balanced `A–M` (`1`) vs. `N–Z` (`0`) *(ICML 2006 `LETTER.p2`)*, or imbalanced `'A'` vs. rest *(Sample Report)* | [UCI Page](https://archive.ics.uci.edu/dataset/59/letter+recognition) · [Direct ZIP](https://archive.ics.uci.edu/static/public/59/letter+recognition.zip) |
| **Covertype (Forest Cover)** | `31` | 581,012 | 54 | **ICML 2006 & ICML 2008 (`COVTYPE`)** | Largest class (`Cover_Type == 1` or `2`) vs. all other classes (stratified subsample e.g. 25k–50k recommended for RBF-SVM) | [UCI Page](https://archive.ics.uci.edu/dataset/31/covertype) · [Direct ZIP](https://archive.ics.uci.edu/static/public/31/covertype.zip) |
| **Avila** | `459` | 20,867 | 10 | **COGS 118A Sample Report** ("Hard" dataset) | Copyist `'A'` (`1`, ~41%) vs. all other copyists (`0`) | [UCI Page](https://archive.ics.uci.edu/dataset/459/avila) · [Direct ZIP](https://archive.ics.uci.edu/static/public/459/avila.zip) |
| **Bank Marketing** | `222` | 45,211 | 16 | Large imbalanced tabular UCI benchmark | Subscribed `'yes'` (`1`, ~11.7%) vs. `'no'` (`0`) | [UCI Page](https://archive.ics.uci.edu/dataset/222/bank+marketing) · [Direct ZIP](https://archive.ics.uci.edu/static/public/222/bank+marketing.zip) |
| **Gisette** | `170` | 7,000 | 5,000 | **ICML 2008** (Ultra-high-dimensional handwritten `4` vs. `9`) | `+1` (`1`) vs. `-1` (`0`) | [UCI Page](https://archive.ics.uci.edu/dataset/170/gisette) · [Direct ZIP](https://archive.ics.uci.edu/static/public/170/gisette.zip) |

---

## How to Fetch Datasets in Code

### Option A: Automatic Download & Caching (Built into `src/data_loader.py`)
Running `load_binary_dataset()` automatically fetches the dataset via `ucimlrepo` (or `fetch_openml` for Madelon) and caches a fast Parquet copy in `data/raw/<dataset>.parquet`:
```python
from src.config import load_all_configs
from src.data_loader import load_binary_dataset

env, exp_cfg, _, ds_cfg = load_all_configs()
for name in exp_cfg["active_datasets"]:
    X, y = load_binary_dataset(name, ds_cfg["datasets"][name], env.data_dir)
    print(f"{name}: X={X.shape}, pos_rate={y.mean():.3f}")
```

### Option B: Manual Download via Direct ZIP Links
If UCI's API is temporarily slow, click any **Direct ZIP** link in the table above and extract into `data/raw/<dataset_name>/`.
