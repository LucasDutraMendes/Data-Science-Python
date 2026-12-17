# -*- coding: utf-8 -*-
"""
Project : Census Dataset
Script  : 01_Data_Preprocessing.py
Purpose : Explore and preprocess the Census dataset for machine learning,
          including categorical encoding, feature standardization,
          train/test splitting, and data serialization.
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

from preprocessing import prepare_census

PROJECT_DIR = Path(__file__).resolve().parent

# In[ ]: Load the Dataset

# Load the Census dataset
census = pd.read_csv(PROJECT_DIR / "00_census.csv")

# Display descriptive statistics
census.describe()

# Display dataset information
census.info()

# In[ ]: Exploratory Data Analysis (EDA)

# Check for missing values
census.isnull().sum()

# Analyze the distribution of the target variable
np.unique(
    census["income"],
    return_counts=True)

# Display the target variable distribution
sns.countplot(
    x=census["income"])

plt.show()

# Plot age distribution
plt.hist(
    census["age"])

plt.show()

# Plot education level distribution
plt.hist(
    census["education-num"])

plt.show()

# In[ ]: Data Visualization

# Visualize the relationship between workclass and age
grafico = px.treemap(
    census,
    path=["workclass", "age"])

grafico.show()

# Visualize occupation categories
grafico2 = px.parallel_categories(
    census,
    dimensions=["occupation"])

grafico2.show()

# In[ ]: Train/test split and training-only preprocessing

(
    x_census_treinamento, x_census_teste,
    y_census_treinamento, y_census_teste, preprocessor
) = prepare_census(census)

print("Train shape:", x_census_treinamento.shape)
print("Test shape:", x_census_teste.shape)

# In[ ]: Data Serialization

# Save the processed datasets for later modeling
with open(PROJECT_DIR / "census.pkl", mode="wb") as f2:

    pickle.dump(
        [
            x_census_treinamento,
            y_census_treinamento,
            x_census_teste,
            y_census_teste
        ],
        f2
    )
