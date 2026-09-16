import os

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

from feature_pipeline import FEATURE_COLUMNS

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)  # code/ -> project root

FEATURES_CSV = os.path.join(PROJECT_ROOT, "dataset", "features.csv")
MODEL_DIR = os.path.join(PROJECT_ROOT, "models")
MODEL_PATH = os.path.join(MODEL_DIR, "detector_model.pkl")


def load_dataset():
    if not os.path.exists(FEATURES_CSV):
        raise FileNotFoundError(f"{FEATURES_CSV} not found. Run build_features.py first.")
    df = pd.read_csv(FEATURES_CSV)
    print(f"Loaded {len(df)} samples from {FEATURES_CSV}")
    print(df["label"].value_counts().to_string())
    return df


def train_and_evaluate(df):
    X = df[FEATURE_COLUMNS]
    y = df["label"].map({"genuine": 1, "impersonation": 0})

    n_samples = len(df)
    print(f"\nTotal samples: {n_samples} ({(y == 1).sum()} genuine, {(y == 0).sum()} impersonation)")
    print(f"Feature count: {len(FEATURE_COLUMNS)} -- with a small dataset, watch for overfitting; "
          f"evaluate_model.py's leave-one-brand-out result is the trustworthy number, not this one.")

    if n_samples < 25:
        print(
            "\n[!] NOTE: This is a small prototype dataset. The model below is "
            "trained on all available data and evaluated on the same data, purely "
            "to confirm the pipeline works end-to-end. Use evaluate_model.py for an "
            "honest, leakage-free accuracy number."
        )
        X_train, y_train = X, y
        X_test, y_test = X, y
    else:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, stratify=y, random_state=42
        )

    # class_weight="balanced" compensates for having far more impersonation
    # samples than genuine ones in this small dataset. L2 regularization
    # (sklearn's default) matters more here than in the original 4-feature
    # model, since we now have 12 features on a still-small dataset.
    model = LogisticRegression(class_weight="balanced", max_iter=2000)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    print("\n--- Evaluation (in-sample / simple split, NOT leave-one-brand-out) ---")
    print(classification_report(
        y_test, y_pred, target_names=["impersonation", "genuine"], zero_division=0
    ))
    print("Confusion matrix (rows=actual, cols=predicted) [impersonation, genuine]:")
    print(confusion_matrix(y_test, y_pred))

    print("\n--- Learned feature weights ---")
    print("(Positive weight = pushes prediction toward 'genuine';")
    print(" Negative weight = pushes prediction toward 'impersonation')")
    for name, coef in sorted(zip(FEATURE_COLUMNS, model.coef_[0]), key=lambda x: -abs(x[1])):
        print(f"  {name:28s}: {coef:+.3f}")

    return model


def save_model(model):
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"\nSaved trained model -> {MODEL_PATH}")


def main():
    df = load_dataset()
    model = train_and_evaluate(df)
    save_model(model)
    print("\nDone. Model is ready to be used by detector.py")


if __name__ == "__main__":
    main()