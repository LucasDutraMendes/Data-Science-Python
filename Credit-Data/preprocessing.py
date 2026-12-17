"""Leakage-safe credit dataset preprocessing."""
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def prepare_credit(data):
    """Treat nonpositive ages as missing and learn imputation/scale on train only."""
    X = data[["age", "income", "loan"]].copy()
    X.loc[X["age"] <= 0, "age"] = np.nan
    y = data["default"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=0, stratify=y
    )
    preprocessor = Pipeline([
        ("imputer", SimpleImputer(strategy="mean")),
        ("scaler", StandardScaler()),
    ])
    return (
        preprocessor.fit_transform(X_train), preprocessor.transform(X_test),
        y_train.to_numpy(), y_test.to_numpy(), preprocessor
    )
