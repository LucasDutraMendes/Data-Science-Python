# -*- coding: utf-8 -*-
"""
Project : Credit Data Dataset
Script  : 01_Data_Preprocessing.py
Purpose : Explore and preprocess the Credit Data dataset for machine
          learning classification models.
Author  : Lucas Dutra Mendes
"""

# In[ ]: Import Required Packages

from pathlib import Path
import pickle                          # Data serialization
import numpy as np                     # Numerical computing
import pandas as pd                    # Data manipulation
import seaborn as sns                  # Statistical data visualization
import matplotlib.pyplot as plt        # Data visualization
import plotly.express as px            # Interactive data visualization

from preprocessing import prepare_credit

PROJECT_DIR = Path(__file__).resolve().parent

# In[ ]: Load the Dataset

# Load the Credit Data dataset
base = pd.read_csv(PROJECT_DIR / "00_credit_data.csv")

# In[ ]: Exploratory Data Analysis (EDA)

# Display the first observations
base.head(27)

# Display the last observations
base.tail(6)

# Display descriptive statistics
base.describe()

# Analyze extreme income values
base[base["income"] >= 69995.685578]

# Analyze very low loan values
base[base["loan"] <= 1.377630]

# Analyze the target variable distribution
np.unique(
    base["default"],
    return_counts=True
)

# In[ ]: Train/test split and training-only preprocessing

(
    x_credit_treinamento, x_credit_teste,
    y_credit_treinamento, y_credit_teste, preprocessor
) = prepare_credit(base)

print("Train shape:", x_credit_treinamento.shape)
print("Test shape:", x_credit_teste.shape)

# In[ ]: Data Visualization

# Plot target variable distribution
sns.countplot(
    x=base["default"])

plt.show()

# Plot age distribution
plt.hist(
    base["age"])

plt.show()

# Plot income distribution
plt.hist(
    base["income"])

plt.show()

# Plot loan distribution
plt.hist(
    base["loan"])

plt.show()

# Explore relationships among the predictor variables
# colored by the target variable
grafico = px.scatter_matrix(
    base,
    dimensions=["age", "income", "loan"],
    color="default")

grafico.show()

# In[ ]: Data Serialization

# Save the preprocessed datasets for later modeling
with open(PROJECT_DIR / "credit.pkl", mode="wb") as f:

    pickle.dump(
        [
            x_credit_treinamento,
            y_credit_treinamento,
            x_credit_teste,
            y_credit_teste
        ],
        f
    )
