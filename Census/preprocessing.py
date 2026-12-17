"""Leakage-safe Census preprocessing used by the classification scripts."""
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def prepare_census(data):
    """Split raw rows, then fit each transformation only on training data."""
    X = data.drop(columns=["income"])
    y = data["income"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=0, stratify=y
    )
    categorical = X.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    numeric = X.columns.difference(categorical, sort=False).tolist()
    preprocessor = ColumnTransformer([
        ("categories", OneHotEncoder(handle_unknown="ignore"), categorical),
        ("numbers", StandardScaler(), numeric),
    ], sparse_threshold=0)
    x_train = preprocessor.fit_transform(X_train)
    x_test = preprocessor.transform(X_test)
    return x_train, x_test, y_train.to_numpy(), y_test.to_numpy(), preprocessor
