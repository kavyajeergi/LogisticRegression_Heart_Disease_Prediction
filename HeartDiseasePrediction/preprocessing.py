import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

NUMERICAL_FEATURES = [
    "age", "trestbps", "chol", "thalach", "oldpeak"
]

CATEGORICAL_FEATURES = [
    "sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"
]

TARGET = "target"
FEATURE_COLUMNS = NUMERICAL_FEATURES + CATEGORICAL_FEATURES


def load_data(file_path):
    df = pd.read_csv(file_path)
    df = df.replace("?", float("nan"))
    df = df.loc[:, ~df.columns.astype(str).str.startswith("Unnamed:")]

    required_columns = FEATURE_COLUMNS + [TARGET]
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    df = df[required_columns].copy()

    for col in required_columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=[TARGET]).drop_duplicates()

    if not set(df[TARGET].unique()).issubset({0, 1}):
        raise ValueError(
            "The target column must contain only 0 and 1. "
            "If your dataset uses values 0-4, convert them to binary "
            "according to your assignment's definition before training."
        )

    X = df[FEATURE_COLUMNS]
    y = df[TARGET].astype(int)
    return X, y


def split_data(X, y):
    return train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )


def create_preprocessor():
    numerical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    return ColumnTransformer([
        ("numerical", numerical_pipeline, NUMERICAL_FEATURES),
        ("categorical", categorical_pipeline, CATEGORICAL_FEATURES)
    ])


def prepare_data(file_path):
    X, y = load_data(file_path)
    X_train, X_test, y_train, y_test = split_data(X, y)
    return X_train, X_test, y_train, y_test, create_preprocessor()
