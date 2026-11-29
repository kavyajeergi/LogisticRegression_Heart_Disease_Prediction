# Heart Disease Prediction

Educational binary-classification project using a scikit-learn Logistic Regression pipeline and Streamlit.

## Project files

- `preprocessing.py`: dataset validation, train/test split, and preprocessing pipeline.
- `train_model.py`: GridSearchCV training, evaluation, and model artifact creation.
- `app.py`: Streamlit inference UI.
- `requirements.txt`: Python dependencies.

## Dataset requirement

Place your dataset in this folder as `heart-1.csv`. It must contain these columns:

`age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal, target`

The `target` column must contain only `0` and `1`. If your source dataset uses target values `0` through `4`, decide and document the binary mapping before training. Also verify that the categorical encodings used by the Streamlit dropdowns match your dataset.

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate  # macOS/Linux
pip install -r requirements.txt
python train_model.py
streamlit run app.py
```

Training creates `heart_logistic_model.joblib`. The artifact contains the fitted preprocessing pipeline and classifier together.

## Deploy

Push the source files, `requirements.txt`, and the generated `heart_logistic_model.joblib` to GitHub. In Streamlit Community Cloud, select this repository and set the main file path to `app.py`.

Include `heart-1.csv` in GitHub only if you have permission to distribute it; the deployed app does not need the CSV once the model artifact has been trained.

## Important

This is an educational demonstration, not a clinically validated diagnostic system. Its output must not be used for medical decisions. Only load trusted joblib/pickle artifacts.
