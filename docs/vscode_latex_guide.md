# Editing & Compiling LaTeX from VS Code on Windows (WSL2)

Because this project lives inside your **WSL2 Linux filesystem** (`/home/princejay139/local/cogs118a-final-project`), the cleanest, fastest way to edit both Python and LaTeX from Windows VS Code is through the official **WSL extension** (so VS Code runs its Python & LaTeX extensions natively inside WSL).

---

## Step 1: Open the Project in VS Code (WSL Mode)

Choose **either** method:

### Method A — From your WSL Terminal (Fastest)
```bash
cd /home/princejay139/local/cogs118a-final-project
code .
```

### Method B — From VS Code on Windows
1. Install the **WSL** extension (`ms-vscode-remote.remote-wsl`) in VS Code if you don't already have it.
2. Click the green **`><`** button in the bottom-left corner of VS Code → **Connect to WSL**.
3. Go to **File → Open Folder...** and select:
   `/home/princejay139/local/cogs118a-final-project`

> **Important:** Avoid opening via `\\wsl.localhost\Ubuntu\...` in pure Windows mode—connecting via **WSL mode** (bottom-left green badge reads `WSL: Ubuntu`) ensures VS Code directly uses your Linux `.venv` and native Linux `latexmk` / SyncTeX without Windows/Linux path mismatches.

---

## Step 2: Install Recommended Workspace Extensions

When VS Code opens the folder, click **Install** on the bottom-right **"Recommended Extensions"** popup (or press `Ctrl+Shift+X` and search `@recommended`):
- **LaTeX Workshop** (`James-Yu.latex-workshop`) — live LaTeX compilation, side-by-side PDF viewer, SyncTeX, IntelliSense
- **Python** + **Pylance** + **Ruff** + **Jupyter** + **YAML**

`.vscode/settings.json` is **already pre-configured** for your exact WSL paths:
- Python interpreter → `${workspaceFolder}/.venv/bin/python`
- LaTeX compiler → `/home/princejay139/.local/bin/latexmk` (TinyTeX TeX Live)
- Output folder → `paper/build/` (keeps `paper/` free of `.aux`/`.log`/`.bbl` clutter!)

---

## Step 3: Edit, Preview, and SyncTeX Jump

1. Open `paper/main.tex` in VS Code.
2. Press **`Ctrl+Alt+V`** (or click the top-right **"View LaTeX PDF file"** magnifying-glass icon) to open `paper/build/main.pdf` in a split VS Code tab.
3. Every time you press **`Ctrl+S`** on `paper/main.tex` or `paper/references.bib`, **LaTeX Workshop** automatically recompiles and refreshes the PDF tab.
4. **Two-way Jump (SyncTeX):**
   - **Code → PDF:** Place cursor on a line in `main.tex` and press **`Ctrl+Alt+J`**.
   - **PDF → Code:** Hold **`Ctrl` + Left-Click** anywhere in the PDF tab to jump straight to that line in `main.tex`!

---

## CLI Build & Word Count Commands

If you ever want to compile or check word count (>1,000 words required, excluding references) from the terminal:
```bash
cd /home/princejay139/local/cogs118a-final-project/paper

# Compile PDF + BibTeX into paper/build/main.pdf
~/.local/bin/latexmk -pdf -synctex=1 -interaction=nonstopmode -outdir=build main.tex

# Count report words (excluding LaTeX commands and bibliography)
~/.local/bin/texcount -inc -nobib main.tex
```
