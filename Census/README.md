# Census Dataset - Classification Models

**Status:** Executed and re-evaluated — December 2026

This project explores the **Census** dataset using different machine learning classification models in **Python** to predict income categories based on demographic and socioeconomic characteristics.

The project covers the complete workflow from data exploration and preprocessing through feature encoding, model training, evaluation, and comparison of multiple classification algorithms.

---

## Dataset

The **Census** dataset contains demographic and socioeconomic information used to classify individuals according to their income level.

**Target Variable**

- Income

**Examples of Predictor Variables**

- Age
- Workclass
- Education
- Marital Status
- Occupation
- Relationship
- Race
- Sex
- Education Number
- Capital Gain
- Capital Loss
- Hours per Week
- Native Country

---

## Objectives

- Explore the Census dataset and its main characteristics.
- Identify and inspect missing values.
- Analyze the distribution of the target variable.
- Encode categorical variables.
- Apply feature standardization.
- Split the dataset into training and testing sets.
- Build and evaluate different classification models.
- Compare model performance using accuracy and classification metrics.
- Analyze confusion matrices and class-level performance.
- Identify suitable machine learning approaches for the dataset.

---

## Project Structure

```text
Census/
│
├── 01_Data_Preprocessing.py
│   ├── Dataset Loading
│   ├── Exploratory Data Analysis (EDA)
│   ├── Missing Value Check
│   ├── Class Distribution Analysis
│   ├── Data Visualization
│   ├── One-Hot Encoding
│   ├── Train/Test Split
│   ├── Training-only preprocessing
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
└── README.md
```

## Reproduced test-set evaluation

Preprocessing fitted imputation, encoding and scaling on training data only, where applicable. The three classifiers use the same seeded split (27,676 training rows and 4,885 held-out test rows). Balanced accuracy is the mean recall across classes.

| Model | Accuracy | Balanced accuracy |
|---|---:|---:|
| Gaussian Naive Bayes | 55.37% | 69.33% |
| Decision Tree | 81.27% | 74.60% |
| Random Forest | 85.85% | 77.97% |

![Model comparison on the held-out test set](results.svg)

Random Forest achieved the highest accuracy and balanced accuracy of the three comparable models. These single-split educational results do not establish operational validity or fairness.

## Run locally

Install the pinned direct dependencies from the repository root, then run the numbered scripts in order, or execute `python scripts/run_all.py Census`. See [dataset provenance](../DATASETS.md) and [validation summary](../docs/validation.md).

## Author

Lucas Dutra Mendes
