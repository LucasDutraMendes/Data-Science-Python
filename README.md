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

The tests check syntax and leakage-safe preprocessing with synthetic data; they are not full statistical model validation. The dependency list is not a verified lockfile. Some projects contain historical in-sample or test metrics, not newly reproduced benchmarks.

## Data and responsible use

The included CSVs are educational datasets. Data provenance and redistribution terms must be checked before reuse elsewhere. The models are not suitable for operational decisions involving health, credit or personal characteristics without independent validation and fairness analysis.

## Author

Lucas Dutra Mendes
