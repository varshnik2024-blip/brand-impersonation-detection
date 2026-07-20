"""
train_model.py

Trains a classifier on dataset/features.csv to distinguish genuine websites
from brand-impersonation attempts, using the 4 similarity signals:
    screenshot_sim, favicon_sim, title_sim, domain_sim

Saves the trained model to models/detector_model.pkl so detector.py can load
it later for real-time predictions.

Run:
    python train_model.py
"""

import os

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)  # code/ -> project root

FEATURES_CSV = os.path.join(PROJECT_ROOT, "dataset", "features.csv")
MODEL_DIR = os.path.join(PROJECT_ROOT, "models")
MODEL_PATH = os.path.join(MODEL_DIR, "detector_model.pkl")

FEATURE_COLUMNS = ["screenshot_sim", "favicon_sim", "title_sim", "domain_sim"]


def load_dataset():
    if not os.path.exists(FEATURES_CSV):
        raise FileNotFoundError(
            f"{FEATURES_CSV} not found. Run build_features.py first."
        )
    df = pd.read_csv(FEATURES_CSV)
    print(f"Loaded {len(df)} samples from {FEATURES_CSV}")
    print(df["label"].value_counts().to_string())
    return df


def train_and_evaluate(df):
    X = df[FEATURE_COLUMNS]
    y = df["label"].map({"genuine": 1, "impersonation": 0})

    n_samples = len(df)
    print(f"\nTotal samples: {n_samples} "
          f"({(y == 1).sum()} genuine, {(y == 0).sum()} impersonation)")

    if n_samples < 25:
        print(
            "\n[!] NOTE: This is a small prototype dataset. The model below is "
            "trained on all available data and evaluated on the same data, purely "
            "to confirm the pipeline works end-to-end. As you scale to more brands "
            "and collect more real genuine/impersonation samples, switch to a "
            "proper train/test split (or cross-validation) for a trustworthy "
            "accuracy number."
        )
        X_train, y_train = X, y
        X_test, y_test = X, y
    else:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, stratify=y, random_state=42
        )

    # class_weight="balanced" compensates for having far more impersonation
    # samples than genuine ones in this small dataset.
    model = LogisticRegression(class_weight="balanced", max_iter=1000)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    print("\n--- Evaluation ---")
    print(classification_report(
        y_test, y_pred, target_names=["impersonation", "genuine"], zero_division=0
    ))
    print("Confusion matrix (rows=actual, cols=predicted) [impersonation, genuine]:")
    print(confusion_matrix(y_test, y_pred))

    print("\n--- Learned feature weights ---")
    print("(Positive weight = pushes prediction toward 'genuine';")
    print(" Negative weight = pushes prediction toward 'impersonation')")
    for name, coef in zip(FEATURE_COLUMNS, model.coef_[0]):
        print(f"  {name:16s}: {coef:+.3f}")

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
