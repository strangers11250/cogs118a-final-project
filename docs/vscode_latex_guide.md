# Editing & Compiling LaTeX in VS Code (Including Windows + WSL)

This workspace includes pre-configured `.vscode/` settings for Python (`.venv`) and **LaTeX Workshop** (`latexmk` -> `paper/build/main.pdf`).

---

## 1. Open the Repository in VS Code

### Local Linux / macOS or WSL Terminal
From the repository root:
```bash
code .
```

### From VS Code on Windows (Connecting to WSL)
1. Install the **WSL** extension (`ms-vscode-remote.remote-wsl`) in VS Code.
2. Click the green **`><`** button in the bottom-left corner → **Connect to WSL**.
3. Open the cloned `cogs118a-final-project` folder inside your WSL filesystem.

> **Tip:** Open the workspace inside a **WSL session** rather than via a `\\wsl.localhost\...` UNC path so VS Code uses the Linux `.venv` and TeX Live toolchain directly.

---

## 2. Install Recommended Workspace Extensions

Accept the **"Recommended Extensions"** prompt (or search `@recommended` in the Extensions panel):
- **LaTeX Workshop** (`James-Yu.latex-workshop`) — live LaTeX build, split-tab PDF viewer, SyncTeX
- **Python**, **Pylance**, **Ruff**, **Jupyter**, and **YAML**

Ensure `latexmk`, `pdflatex`, and `bibtex` are on your shell `PATH` (e.g., via TeX Live or TinyTeX in `~/.local/bin`).

---

## 3. Edit, Preview, and SyncTeX Jump

1. Open `paper/main.tex` in VS Code.
2. Press **`Ctrl+Alt+V`** (or click **"View LaTeX PDF file"** in the top-right editor toolbar) to open `paper/build/main.pdf` in a split tab.
3. Saving `paper/main.tex` or `paper/references.bib` (**`Ctrl+S`**) automatically recompiles and refreshes the PDF preview.
4. **Two-way SyncTeX navigation:**
   - **Source → PDF:** Place the cursor on a line in `main.tex` and press **`Ctrl+Alt+J`**.
   - **PDF → Source:** **`Ctrl` + Left-Click** (or `Cmd` + Click on macOS) in the PDF tab to jump to the corresponding LaTeX line.

---

## 4. CLI Build & Word Count

```bash
cd paper

# Compile PDF + BibTeX into paper/build/main.pdf
latexmk -pdf -synctex=1 -interaction=nonstopmode -outdir=build main.tex

# Count report words (excluding LaTeX commands and bibliography)
texcount -inc -nobib main.tex
```
