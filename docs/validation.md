# Execution and model validation

On 17 December 2026 all 14 numbered Python scripts across six projects completed with exit status 0 in Python 3.12.16 using the direct dependency versions in [requirements.txt](../requirements.txt). Plots used a noninteractive backend.

| Project | Scripts completed | Reproduced observation |
|---|---:|---|
| Advertising | 2/2 | Baseline OLS R² 0.897; transformed response R² 0.908 (in-sample; different response scale) |
| Auto-MPG | 1/1 | Baseline OLS R² 0.824 (in-sample) |
| Cardiovascular Disease | 1/1 | Multinomial model script executed; no held-out benchmark claimed |
| Titanic | 1/1 | ROC AUC 0.89925 on fitted data; not held-out performance |
| [Census](../Census/) | 4/4 | Three classifiers evaluated on shared held-out rows |
| [Credit Data](../Credit-Data/) | 5/5 | Three comparable classifiers plus independent CN2 split |

Execution success does not establish assumptions, fairness, generalization or external validity. Regression fit statistics must not be compared directly across transformed response scales. Earlier results in comments and reports remain historical.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python scripts/run_all.py
```

Direct dependency pins record the tested environment; they are not a fully hashed transitive lockfile.
