# Intelligent Extract Tables Metric

Evaluation toolkit for measuring the quality of extracted tables (OCR) against ground truth (Human-in-the-Loop) using GriTS metrics. [GriTS (Grid Table Similarity)](https://arxiv.org/abs/2203.12555). It compares CSV tables cell-by-cell via a 2D dynamic-programming alignment and reports precision, recall, and F-score.

## How It Works

The project uses **GriTS_Con** (content variant), which:

1. Builds a reward matrix between every pair of cells in the ground truth and predicted tables using **LCS (Longest Common Subsequence) similarity**.
2. Solves a **Factored 2D Most-Similar Substructures** alignment — a polynomial-time heuristic that aligns rows then columns.
3. Computes **precision**, **recall**, **F-score**, and an **upper-bound score** from the aligned cells.
4. Computes a **macro-average** across all evaluated tables — the arithmetic mean of each metric (precision, recall, F-score, upper-bound score) over the *n* matched file pairs.

```mermaid
flowchart LR
    A[input/ground_truth/*.csv] --> C[Match files by naming convention]
    B[input/extracted/*.csv] --> C
    C --> D[evaluate_single_table]
    D --> E["GriTS_Con\n(LCS similarity + Factored 2D-MSS alignment)"]
    E --> F[Precision / Recall / F-score / Upper Bound]
    F --> G[output/results.csv]
```

## Project Structure

```
├── main.py              # Entry point — reads input, runs evaluation, writes output
├── requirements.txt     # Python dependencies
├── input/
│   ├── ground_truth/    # Place ground truth CSV files here
│   └── extracted/       # Place extracted (from OCR) CSV files here
├── output/              # Evaluation results are written here
│   └── results.csv      # Generated after running main.py
└── src/
    ├── __init__.py
    ├── eval.py          # File I/O, table matching, evaluation orchestration
    └── grits.py         # GriTS metric implementation (alignment, scoring)
```

## Setup

> **Requires Python 3.12+** — the pinned dependency versions in `requirements.txt` target Python 3.12.

From a system Terminal, clone the repository

```bash
git clone https://bitbucket.globaldevtools.bbva.com/bitbucket/scm/~juancarlos.santillan.contractor/ie-tables-metric.git
cd ie-tables-metric
```

Install and activate a virtual environment to isolate dependencies

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

1. Drop ground truth CSVs into folder `input/ground_truth/`.
2. Drop corresponding extracted CSVs (from OCR) into folder `input/extracted/`.
3. Run:

```bash
python main.py
```

Results are written to `output/results.csv` with columns:

| Column | Description |
|---|---|
| `filename` | Ground truth file name |
| `fscore` | Harmonic mean of precision and recall |
| `precision` | Fraction of predicted cells that match |
| `recall` | Fraction of ground truth cells that match |
| `upper_bound_score` | Theoretical best F-score from row/column alignment |

### File Matching

Ground truth and extracted files are matched by a naming convention defined in `evaluate_tables()` inside `src/eval.py`. Currently:

- `*_BG_ori*` → `*_balance_table_raw*`
- `*_EERR_ori*` → `*_results_table_raw*`

Update the `.replace()` calls in `evaluate_tables()` to change the mapping.

## CSV Format

Input CSVs should be **headerless** grids where each cell contains the text content of the corresponding table cell. Empty cells are treated as empty strings. Example:

```
Activo,Notas,2024,2023
Efectivo,,"$ 1,904,390","$ 766,225"
Clientes,5,"115,172","155,036"
```
Will be evaluated as:

| Activo | Notas | 2024 | 2023 |
|---|---|---|---|
| Efectivo |  | $ 1,904,390 | $ 766,225 |
| Clientes | 5 | 115,172 | 155,036 |
