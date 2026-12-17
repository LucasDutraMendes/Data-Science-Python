# Data Science with Python

Applied statistical modeling and machine learning projects in Python, including exploratory analysis, model diagnostics and reproducible preprocessing.

## Projects

| Project | Focus |
|---|---|
| [Advertising](Advertising/) | OLS and transformations |
| [Auto-MPG](Auto-MPG/) | OLS regression; transformations planned |
| [Cardiovascular-Disease](Cardiovascular-Disease/) | Multinomial logistic regression |
| [Titanic](Titanic/) | Binary GLM, ROC and model diagnostics |
| [Census](Census/) | Naive Bayes, decision tree and random forest |
| [Credit-Data](Credit-Data/) | Naive Bayes, decision tree, random forest and CN2 |

## Setup

Use Python 3.12 and create a virtual environment:

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Run scripts from the repository root using their actual paths (for example, `python Census/01_Data_Preprocessing.py`). Run numbered scripts in order. Census and Credit-Data preprocessing writes local pickle files required by the subsequent models; never load untrusted pickle artifacts. Advertising's second script loads the baseline if needed. The remaining projects contain interactive exploratory plots.

## Automated checks

```bash
python -m compileall -q Advertising Auto-MPG Cardiovascular-Disease Census Credit-Data Titanic tests
python -m unittest discover -s tests -v
```

The unit tests check leakage-safe preprocessing. All 14 numbered scripts also executed successfully in December 2026; see [validation and reproduced results](docs/validation.md). Direct dependency versions are pinned to the tested environment, not a full transitive lockfile.

Run the complete noninteractive smoke test with `python scripts/run_all.py`.

## Data and responsible use

The included CSVs are educational datasets. See [dataset provenance and license status](DATASETS.md) before reuse. The models are not suitable for operational decisions involving health, credit or personal characteristics without independent validation and fairness analysis.

## Author

Lucas Dutra Mendes
