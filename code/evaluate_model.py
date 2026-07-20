"""
evaluate_model.py

Properly evaluates the classifier the way it will actually behave in the
real world, avoiding two common mistakes:

    1. DATA LEAKAGE: if we split train/test by random ROW, the same brand
       (e.g. Amazon) can appear in both the training set and the test set.
       The model then partly "already knows" that brand when it's tested,
       making the evaluation look better than it really is.

       Fix: LEAVE-ONE-BRAND-OUT cross-validation. For every brand, we train
       on ALL OTHER brands and test only on that one held-out brand, then
       combine the results across every brand. No brand is ever in both
       train and test at the same time.

    2. TRUSTING THE DEFAULT 0.5 THRESHOLD BLINDLY: the model outputs a
       probability (e.g. "73% genuine"), and by default anything above 50%
       is called "genuine." But for a security tool, missing a real
       impersonation attempt (a false negative) is usually worse than
       incorrectly flagging a genuine site (a false positive). This script
       shows precision/recall at several thresholds so you can choose one
       on purpose, instead of accepting 0.5 by default.

Run:
    python evaluate_model.py
"""

import os

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_recall_curve,
)
from sklearn.model_selection import LeaveOneGroupOut

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
FEATURES_CSV = os.path.join(PROJECT_ROOT, "dataset", "features.csv")

FEATURE_COLUMNS = ["screenshot_sim", "favicon_sim", "title_sim", "domain_sim"]


def load_dataset():
    if not os.path.exists(FEATURES_CSV):
        raise FileNotFoundError(f"{FEATURES_CSV} not found. Run build_features.py first.")
    df = pd.read_csv(FEATURES_CSV)
    df["label_binary"] = df["label"].map({"genuine": 1, "impersonation": 0})
    return df


def leave_one_brand_out_evaluation(df):
    """
    For every brand, train on all OTHER brands and predict on the held-out
    brand. Collects the predicted probability for every sample this way —
    each sample is only ever predicted using a model that never saw its
    own brand during training.
    """
    X = df[FEATURE_COLUMNS].values
    y = df["label_binary"].values
    groups = df["brand"].values

    logo = LeaveOneGroupOut()
    out_of_fold_probs = pd.Series(index=df.index, dtype=float)

    print("--- Leave-one-brand-out evaluation ---")
    print("(each brand is predicted using a model that never trained on that brand)\n")

    for train_idx, test_idx in logo.split(X, y, groups):
        held_out_brand = groups[test_idx][0]
        X_train, y_train = X[train_idx], y[train_idx]
        X_test = X[test_idx]

        model = LogisticRegression(class_weight="balanced", max_iter=1000)
        model.fit(X_train, y_train)

        probs = model.predict_proba(X_test)[:, 1]  # probability of "genuine"
        out_of_fold_probs.iloc[test_idx] = probs

        print(f"  Held out '{held_out_brand}': trained on {len(train_idx)} samples "
              f"from other brands, tested on {len(test_idx)} samples from '{held_out_brand}'")

    return out_of_fold_probs


def evaluate_at_threshold(y_true, probs, threshold):
    predictions = (probs >= threshold).astype(int)
    report = classification_report(
        y_true, predictions, target_names=["impersonation", "genuine"],
        zero_division=0, output_dict=True,
    )
    cm = confusion_matrix(y_true, predictions)
    return report, cm


def print_threshold_comparison(y_true, probs):
    print("\n--- Precision / Recall at different thresholds ---")
    print("(Threshold = how confident the model must be before saying 'Genuine')\n")

    header = f"{'Threshold':>10s} {'Genuine Precision':>18s} {'Genuine Recall':>15s} {'Impersonation Recall':>21s}"
    print(header)
    print("-" * len(header))

    for threshold in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
        report, _ = evaluate_at_threshold(y_true, probs, threshold)
        genuine_precision = report["genuine"]["precision"]
        genuine_recall = report["genuine"]["recall"]
        impersonation_recall = report["impersonation"]["recall"]
        marker = "  <- default" if threshold == 0.5 else ""
        print(f"{threshold:>10.1f} {genuine_precision:>18.3f} {genuine_recall:>15.3f} "
              f"{impersonation_recall:>21.3f}{marker}")

    print("\nHow to read this:")
    print("  - 'Impersonation Recall' = out of all the REAL fake sites, how many did we catch?")
    print("    For a security tool, this is usually the number that matters most —")
    print("    missing a real impersonation attempt (calling it 'genuine') is the costly mistake.")
    print("  - Lowering the threshold makes the model call fewer sites 'genuine' overall,")
    print("    which tends to increase impersonation recall (catches more fakes),")
    print("    but may reduce genuine precision (flags a few real sites too cautiously).")
    print("  - Raising the threshold does the opposite: more trusting of 'genuine',")
    print("    fewer false alarms, but risks missing some real impersonation attempts.")


def print_final_report(y_true, probs, chosen_threshold=0.5):
    print(f"\n--- Final evaluation at chosen threshold = {chosen_threshold} ---")
    report, cm = evaluate_at_threshold(y_true, probs, chosen_threshold)

    print(classification_report(
        y_true, (probs >= chosen_threshold).astype(int),
        target_names=["impersonation", "genuine"], zero_division=0,
    ))
    print("Confusion matrix (rows=actual, cols=predicted) [impersonation, genuine]:")
    print(cm)


def print_misclassified_samples(df, y_true, probs, threshold=0.5):
    predictions = (probs >= threshold).astype(int)
    wrong = df[y_true != predictions]
    if wrong.empty:
        print("\nNo misclassified samples at this threshold.")
        return
    print(f"\n--- Misclassified samples at threshold={threshold} (worth a closer look) ---")
    for _, row in wrong.iterrows():
        actual = "genuine" if row["label_binary"] == 1 else "impersonation"
        predicted = "genuine" if predictions[df.index.get_loc(row.name)] == 1 else "impersonation"
        print(f"  {row['sample_id']:20s} brand={row['brand']:12s} "
              f"actual={actual:14s} predicted={predicted:14s} "
              f"probs: screenshot={row['screenshot_sim']:.2f} favicon={row['favicon_sim']:.2f} "
              f"title={row['title_sim']:.2f} domain={row['domain_sim']:.2f}")


def main():
    df = load_dataset()
    print(f"Loaded {len(df)} samples across {df['brand'].nunique()} brands "
          f"({(df['label'] == 'genuine').sum()} genuine, "
          f"{(df['label'] == 'impersonation').sum()} impersonation)\n")

    out_of_fold_probs = leave_one_brand_out_evaluation(df)
    y_true = df["label_binary"].values

    print_threshold_comparison(y_true, out_of_fold_probs)

    # CHOSEN_THRESHOLD: change this once you and your boss agree on a value
    # based on the table above (e.g. lower it if catching every fake matters
    # more than avoiding false alarms on genuine sites).
    CHOSEN_THRESHOLD = 0.5
    print_final_report(y_true, out_of_fold_probs, CHOSEN_THRESHOLD)
    print_misclassified_samples(df, y_true, out_of_fold_probs, CHOSEN_THRESHOLD)

    print(
        "\nNOTE: This evaluation is separate from the final saved model in "
        "models/detector_model.pkl (produced by train_model.py). This script "
        "answers 'how trustworthy is this approach, honestly?' — train_model.py "
        "then retrains on ALL data for the best possible real-world model, since "
        "once you trust the approach, using every sample makes the final model "
        "stronger."
    )


if __name__ == "__main__":
    main()
