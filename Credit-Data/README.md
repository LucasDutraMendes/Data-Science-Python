# Credit Data Dataset - Classification Models

**Status:** Executed and re-evaluated — December 2026

This project explores the **Credit Data** dataset using different machine learning classification models in **Python** to predict credit default based on customer characteristics and loan information.

The project covers the complete workflow from exploratory data analysis and data preprocessing through feature standardization, model training, evaluation, and comparison of multiple classification approaches.

---

## Dataset

The **Credit Data** dataset contains information about customers and their credit characteristics.

**Predictor Variables**

- Age
- Income
- Loan

**Target Variable**

- Default

---

## Objectives

- Explore the Credit Data dataset and its main characteristics.
- Identify and treat inconsistent and missing age values.
- Analyze the distribution of the target variable.
- Standardize the predictor variables.
- Split the dataset into training and testing sets.
- Build and evaluate different classification models.
- Compare model performance using classification accuracy and evaluation metrics.
- Analyze confusion matrices and classification reports.
- Explore rule-based classification using CN2.
- Compare different machine learning approaches for credit default prediction.

---

## Project Structure

```text
Credit-Data/
│
├── 01_Data_Preprocessing.py
│   ├── Dataset Loading
│   ├── Exploratory Data Analysis (EDA)
│   ├── Data Cleaning
│   ├── Missing Value Treatment
│   ├── Class Distribution Analysis
│   ├── Feature Selection
│   ├── Train/Test Split
│   ├── Training-only preprocessing
│   ├── Data Visualization
│   └── Data Serialization
│
├── 02_Naive_Bayes_Model.py
│   ├── Data Loading
│   ├── Gaussian Naive Bayes
│   ├── Model Evaluation
│   ├── Confusion Matrix
│   ├── Classification Report
│   └── Conclusion
│
├── 03_Decision_Tree_Model.py
│   ├── Data Loading
│   ├── Decision Tree
│   ├── Model Evaluation
│   ├── Confusion Matrix
│   ├── Classification Report
│   ├── Decision Tree Visualization
│   └── Conclusion
│
├── 04_Random_Forest_Model.py
│   ├── Data Loading
│   ├── Random Forest
│   ├── Model Evaluation
│   ├── Confusion Matrix
│   ├── Classification Report
│   └── Conclusion
│
├── 05_CN2_Rule_Learning.py
│   ├── Data Loading
│   ├── Train/Test Split
│   ├── CN2 Rule Learning
│   ├── Rule Inspection
│   ├── Model Prediction
│   ├── Model Evaluation
│   └── Conclusion
│
└── README.md
```

## Reproduced test-set evaluation

Preprocessing fitted imputation, encoding and scaling on training data only, where applicable. The three classifiers use the same seeded split (1,500 training rows and 500 held-out test rows). Balanced accuracy is the mean recall across classes.

| Model | Accuracy | Balanced accuracy |
|---|---:|---:|
| Gaussian Naive Bayes | 92.40% | 78.53% |
| Decision Tree | 97.20% | 91.90% |
| Random Forest | 98.00% | 94.13% |

![Model comparison on the held-out test set](results.svg)

CN2 achieved 97.8% accuracy using its own prepared dataset and independently seeded split. It is excluded from the like-for-like chart.

Random Forest achieved the highest accuracy and balanced accuracy of the three comparable models. These single-split educational results do not establish operational validity or fairness.

## Run locally

Install the pinned direct dependencies from the repository root, then run the numbered scripts in order, or execute `python scripts/run_all.py Credit-Data`. See [dataset provenance](../DATASETS.md) and [validation summary](../docs/validation.md).

## Author

Lucas Dutra Mendes
