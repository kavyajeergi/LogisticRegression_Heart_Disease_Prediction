from pathlib import Path
import joblib

from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, classification_report, confusion_matrix
)

from preprocessing import prepare_data

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "heart-1.csv"
MODEL_PATH = BASE_DIR / "heart_logistic_model.joblib"


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}. Put heart-1.csv in this folder."
        )

    X_train, X_test, y_train, y_test, preprocessor = prepare_data(DATA_PATH)

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(max_iter=2000))
    ])

    param_grid = {
        "classifier__C": [0.01, 0.1, 1, 10, 100],
        "classifier__solver": ["liblinear", "lbfgs"],
        "classifier__class_weight": [None, "balanced"]
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        cv=cv,
        scoring="roc_auc",
        n_jobs=-1,
        verbose=1
    )

    print("Training model...")
    search.fit(X_train, y_train)

    best_model = search.best_estimator_
    print("\nBest parameters:", search.best_params_)
    print("Best cross-validation ROC-AUC:", search.best_score_)

    y_pred = best_model.predict(X_test)
    y_prob = best_model.predict_proba(X_test)[:, 1]

    print("\nTest-set evaluation")
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("Precision:", precision_score(y_test, y_pred, zero_division=0))
    print("Recall:", recall_score(y_test, y_pred, zero_division=0))
    print("F1 score:", f1_score(y_test, y_pred, zero_division=0))
    print("ROC-AUC:", roc_auc_score(y_test, y_prob))
    print("\nClassification report:\n", classification_report(
        y_test, y_pred, zero_division=0
    ))
    print("Confusion matrix:\n", confusion_matrix(y_test, y_pred))

    joblib.dump(best_model, MODEL_PATH)
    print(f"\nSaved complete fitted pipeline to: {MODEL_PATH}")


if __name__ == "__main__":
    main()
