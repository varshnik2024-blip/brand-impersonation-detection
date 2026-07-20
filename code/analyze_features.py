"""
analyze_features.py

Answers the question: "How good is EACH signal alone at telling genuine
from impersonation, before we combine them into one model?"

For every feature (screenshot_sim, favicon_sim, title_sim, domain_sim), this
script:
    1. Prints the average score for genuine vs. impersonation samples
    2. Computes an AUC score (0.5 = useless, 1.0 = perfect) for that single
       feature acting alone as a classifier
    3. Plots a distribution chart showing where genuine vs. fake scores
       cluster for that feature

Output:
    dataset/feature_analysis.png   (one chart per signal)
    Printed summary table in the terminal

Run:
    python analyze_features.py
"""

import os

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import roc_auc_score

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)  # code/ -> project root

FEATURES_CSV = os.path.join(PROJECT_ROOT, "dataset", "features.csv")
OUTPUT_CHART = os.path.join(PROJECT_ROOT, "dataset", "feature_analysis.png")

FEATURE_COLUMNS = ["screenshot_sim", "favicon_sim", "title_sim", "domain_sim"]


def load_dataset():
    if not os.path.exists(FEATURES_CSV):
        raise FileNotFoundError(f"{FEATURES_CSV} not found. Run build_features.py first.")
    df = pd.read_csv(FEATURES_CSV)
    df["label_binary"] = df["label"].map({"genuine": 1, "impersonation": 0})
    return df


def analyze_single_feature(df, feature):
    genuine_scores = df[df["label"] == "genuine"][feature]
    fake_scores = df[df["label"] == "impersonation"][feature]

    genuine_mean = genuine_scores.mean()
    fake_mean = fake_scores.mean()
    separation = genuine_mean - fake_mean  # how far apart the two groups are

    # AUC: how well this ONE feature alone can rank genuine above fake.
    # 0.5 = no better than random guessing, 1.0 = perfect separation.
    try:
        auc = roc_auc_score(df["label_binary"], df[feature])
    except ValueError:
        auc = float("nan")  # happens if all labels are the same, etc.

    return {
        "feature": feature,
        "genuine_mean": round(genuine_mean, 3),
        "fake_mean": round(fake_mean, 3),
        "separation": round(separation, 3),
        "auc": round(auc, 3),
    }


def print_summary(results):
    print("\n--- How well does EACH signal separate genuine vs. fake, alone? ---\n")
    header = f"{'Feature':16s} {'Genuine avg':>12s} {'Fake avg':>10s} {'Separation':>11s} {'AUC':>6s}"
    print(header)
    print("-" * len(header))
    for r in results:
        print(f"{r['feature']:16s} {r['genuine_mean']:>12.3f} {r['fake_mean']:>10.3f} "
              f"{r['separation']:>11.3f} {r['auc']:>6.3f}")

    print("\nHow to read this:")
    print("  - Genuine avg / Fake avg: the average similarity score for each group.")
    print("    Bigger gap between them = the signal separates genuine from fake more clearly.")
    print("  - AUC: 0.5 = this signal alone is basically useless (random guessing).")
    print("         1.0 = this signal alone perfectly separates genuine from fake.")
    print("         Above ~0.8 is considered a strong signal on its own.")

    best = max(results, key=lambda r: r["auc"])
    worst = min(results, key=lambda r: r["auc"])
    print(f"\nStrongest single signal : {best['feature']} (AUC={best['auc']})")
    print(f"Weakest single signal   : {worst['feature']} (AUC={worst['auc']})")


def plot_distributions(df):
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    axes = axes.flatten()

    for ax, feature in zip(axes, FEATURE_COLUMNS):
        genuine_scores = df[df["label"] == "genuine"][feature]
        fake_scores = df[df["label"] == "impersonation"][feature]

        ax.hist(fake_scores, bins=10, alpha=0.6, label="Impersonation", color="#F87171")
        ax.hist(genuine_scores, bins=10, alpha=0.6, label="Genuine", color="#34D399")
        ax.set_title(feature)
        ax.set_xlabel("Similarity score (0-1)")
        ax.set_ylabel("Number of samples")
        ax.legend()

    fig.suptitle("Distribution of each signal: Genuine vs. Impersonation", fontsize=13)
    fig.tight_layout()
    os.makedirs(os.path.dirname(OUTPUT_CHART), exist_ok=True)
    fig.savefig(OUTPUT_CHART, dpi=130)
    print(f"\nSaved distribution chart -> {OUTPUT_CHART}")


def analyze_per_brand(df):
    """
    Breaks the same analysis down brand-by-brand, so you can check whether a
    signal is consistently strong/weak across every brand, or whether the
    pooled result was skewed by just one or two brands.
    """
    print("\n\n--- Same analysis, broken down PER BRAND ---")

    brands = sorted(df["brand"].unique())
    for brand in brands:
        brand_df = df[df["brand"] == brand]
        genuine_count = (brand_df["label"] == "genuine").sum()
        fake_count = (brand_df["label"] == "impersonation").sum()

        print(f"\n[{brand.upper()}]  ({genuine_count} genuine, {fake_count} impersonation samples)")
        header = f"  {'Feature':16s} {'Genuine avg':>12s} {'Fake avg':>10s} {'Separation':>11s} {'AUC':>6s}"
        print(header)
        print("  " + "-" * (len(header) - 2))

        for feature in FEATURE_COLUMNS:
            genuine_scores = brand_df[brand_df["label"] == "genuine"][feature]
            fake_scores = brand_df[brand_df["label"] == "impersonation"][feature]

            genuine_mean = genuine_scores.mean() if len(genuine_scores) else float("nan")
            fake_mean = fake_scores.mean() if len(fake_scores) else float("nan")
            separation = genuine_mean - fake_mean

            try:
                auc = roc_auc_score(brand_df["label_binary"], brand_df[feature])
                auc_str = f"{auc:.3f}"
            except ValueError:
                # Happens if a brand has only one class present (rare, but possible)
                auc_str = "n/a"

            print(f"  {feature:16s} {genuine_mean:>12.3f} {fake_mean:>10.3f} "
                  f"{separation:>11.3f} {auc_str:>6s}")

    print("\nHow to read this: if a feature's AUC/separation is strong for every brand,")
    print("it's a reliable signal in general. If it's strong for some brands but weak")
    print("for others, that signal may depend on brand-specific factors (e.g. how much")
    print("a brand's homepage design varies day-to-day, or how distinctive its favicon is).")


def main():
    df = load_dataset()
    print(f"Loaded {len(df)} samples "
          f"({(df['label'] == 'genuine').sum()} genuine, "
          f"{(df['label'] == 'impersonation').sum()} impersonation)")

    results = [analyze_single_feature(df, feature) for feature in FEATURE_COLUMNS]
    print_summary(results)
    analyze_per_brand(df)
    plot_distributions(df)


if __name__ == "__main__":
    main()
