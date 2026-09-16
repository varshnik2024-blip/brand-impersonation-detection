"""
build_features.py (v2 -- multi-channel identity consistency pipeline)
-----------------------------------------------------------------------
Builds the labeled feature dataset (dataset/features.csv) using the SAME
feature_pipeline.compute_full_feature_vector() function that detector.py
uses at live inference time. This is a deliberate change from the original
script: the original compared suspicious samples against their KNOWN true
impersonated brand (ground truth), which detector.py could never do live
(it has to discover the brand itself). Here, every sample -- genuine and
suspicious alike -- has its target brand DISCOVERED by the same multi-
channel consistency mechanism used live, so the classifier is trained on
exactly the task it will perform.
"""

import csv
import json
import os

import clip
import torch
from PIL import Image

from feature_pipeline import compute_full_feature_vector, compute_original_style_features, FEATURE_COLUMNS, ORIGINAL_STYLE_FEATURE_COLUMNS

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)  # code/ -> project root

OFFICIAL_DIR = os.path.join(PROJECT_ROOT, "dataset", "official")
SUSPICIOUS_DIR = os.path.join(PROJECT_ROOT, "dataset", "suspicious")
OUTPUT_CSV = os.path.join(PROJECT_ROOT, "dataset", "features.csv")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print(f"Loading CLIP model on {DEVICE}...")
MODEL, PREPROCESS = clip.load("ViT-B/32", device=DEVICE)


def get_clip_embedding(image_path):
    """Generates a CLIP embedding for a single image."""
    image = PREPROCESS(Image.open(image_path).convert("RGB")).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        embedding = MODEL.encode_image(image)
    return embedding.cpu().numpy().flatten()


def load_official_brands():
    """
    Loads every official brand's reference data needed by all 4 channels.

    IMPORTANT FIX: the embedding is now computed FRESH from the current
    homepage.png, instead of loading a cached embeddings/<brand>.npy file.

    The cached-file approach caused a real bug found via testing: a brand's
    website content changes over time (banners, promos, live event
    announcements), so a .npy cached from an earlier collection run can
    represent a meaningfully different screenshot than the CURRENT
    homepage.png. When that happens, comparing a fresh target embedding
    against the stale cached reference is NOT a true self-comparison --
    CLIP's broad visual similarity between different websites' screenshots
    can be close enough that an unrelated brand's cached embedding scores
    higher than the brand's own (temporally mismatched) reference. Every
    other reference field (domain, title, favicon) is already re-read from
    the current files on every run; the embedding was the one exception,
    and this fix removes that inconsistency.
    """
    brands = {}
    for brand in sorted(os.listdir(OFFICIAL_DIR)):
        brand_dir = os.path.join(OFFICIAL_DIR, brand)
        meta_path = os.path.join(brand_dir, "meta.json")
        favicon_path = os.path.join(brand_dir, "favicon.png")
        homepage_path = os.path.join(brand_dir, "homepage.png")

        if not (os.path.isdir(brand_dir) and os.path.exists(meta_path)):
            continue

        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)

        embedding = get_clip_embedding(homepage_path) if os.path.exists(homepage_path) else None

        brands[brand] = {
            "domain": meta["domain"],
            "title": meta.get("title", ""),
            "favicon_path": favicon_path if os.path.exists(favicon_path) else None,
            "embedding": embedding,
        }
    return brands


def build_target_dict(sample_dir, domain, title, meta):
    """
    Assembles the `target` dict expected by compute_full_feature_vector(),
    reading the extra fields (visible_text, form_actions) added to meta.json
    by the updated collect_dataset.py / generate_suspicious_samples.py.
    Falls back gracefully to empty values for older meta.json files that
    predate these fields, so re-running on a partially-updated dataset
    doesn't crash -- it just won't benefit from the text/form channels for
    that particular sample until it's re-collected/regenerated.
    """
    homepage_path = os.path.join(sample_dir, "homepage.png")
    favicon_path = os.path.join(sample_dir, "favicon.png")
    return {
        "screenshot_path": homepage_path if os.path.exists(homepage_path) else None,
        "favicon_path": favicon_path if os.path.exists(favicon_path) else None,
        "title": title,
        "domain": domain,
        "visible_text": meta.get("visible_text", ""),
        "form_actions": meta.get("form_actions", []),
    }


def process_genuine_samples(official_brands, rows):
    """Genuine samples: each official homepage run through the full pipeline."""
    for brand, reference in official_brands.items():
        brand_dir = os.path.join(OFFICIAL_DIR, brand)
        meta_path = os.path.join(brand_dir, "meta.json")
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)

        homepage_path = os.path.join(brand_dir, "homepage.png")
        embedding = get_clip_embedding(homepage_path) if os.path.exists(homepage_path) else None

        target = build_target_dict(brand_dir, reference["domain"], reference["title"], meta)
        features, matched_brand, consistency = compute_full_feature_vector(
            target, official_brands, target_embedding=embedding
        )
        # Also compute what the ORIGINAL (pre-improvement) system would have
        # done -- brand chosen by CLIP similarity alone -- so evaluate_model.py
        # can run a fair, apples-to-apples before/after comparison instead of
        # reusing features that already benefited from the new brand-discovery
        # mechanism.
        orig_features, orig_matched_brand = compute_original_style_features(
            target, official_brands, target_embedding=embedding
        )

        rows.append({
            "brand": brand,
            "sample_id": f"{brand}_genuine",
            "matched_brand": matched_brand,
            "orig_matched_brand": orig_matched_brand,
            "abstain": consistency["abstain"],
            "label": "genuine",
            **features,
            **orig_features,
        })
        print(f"[genuine]      {brand:10s} -> matched={matched_brand:10s} "
              f"consistency={features['identity_consistency_score']:.3f} "
              f"idn_gap={features['idn_gap']:.3f}")


def process_suspicious_samples(official_brands, rows):
    """Impersonation samples: brand is DISCOVERED, not assumed, exactly as live inference does."""
    if not os.path.isdir(SUSPICIOUS_DIR):
        print("[!] No dataset/suspicious folder found. Run generate_suspicious_samples.py first.")
        return

    for sample_name in sorted(os.listdir(SUSPICIOUS_DIR)):
        sample_dir = os.path.join(SUSPICIOUS_DIR, sample_name)
        meta_path = os.path.join(sample_dir, "meta.json")
        if not os.path.isdir(sample_dir) or not os.path.exists(meta_path):
            continue

        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)

        true_brand = meta["brand_impersonated"]
        if true_brand not in official_brands:
            print(f"[!] Skipping {sample_name}: no official reference for brand '{true_brand}'")
            continue

        homepage_path = os.path.join(sample_dir, "homepage.png")
        embedding = get_clip_embedding(homepage_path) if os.path.exists(homepage_path) else None

        target = build_target_dict(sample_dir, meta["domain"], meta["title"], meta)
        features, matched_brand, consistency = compute_full_feature_vector(
            target, official_brands, target_embedding=embedding
        )
        orig_features, orig_matched_brand = compute_original_style_features(
            target, official_brands, target_embedding=embedding
        )

        rows.append({
            "brand": true_brand,           # ground truth label for training
            "sample_id": sample_name,
            "matched_brand": matched_brand,  # what the IMPROVED system discovered
            "orig_matched_brand": orig_matched_brand,  # what the ORIGINAL system would have discovered
            "abstain": consistency["abstain"],
            "label": "impersonation",
            **features,
            **orig_features,
        })
        match_note = "" if matched_brand == true_brand else f"  [discovered '{matched_brand}' instead!]"
        print(f"[impersonation] {sample_name:24s} -> matched={matched_brand:10s} "
              f"consistency={features['identity_consistency_score']:.3f} "
              f"idn_gap={features['idn_gap']:.3f}{match_note}")


def sanity_check_genuine_rows(rows):
    """A genuine sample compared to itself should score close to 1.0 on the core signals."""
    problems = []
    for row in rows:
        if row["label"] != "genuine":
            continue
        low_scores = [
            name for name in ["screenshot_sim", "favicon_sim", "title_sim", "domain_sim"]
            if row[name] < 0.5
        ]
        if low_scores:
            problems.append((row["brand"], low_scores))

    if problems:
        print("\n[!] WARNING: some genuine samples have suspiciously low core-signal scores.")
        print("    Re-check that brand's folder under dataset/official/<brand>/.\n")
        for brand, low_scores in problems:
            print(f"    - {brand}: broken signal(s) -> {', '.join(low_scores)}")
        print()


def main():
    if not os.path.isdir(OFFICIAL_DIR):
        print("[!] dataset/official not found. Run collect_dataset.py first.")
        return

    official_brands = load_official_brands()
    print(f"Loaded official references for: {', '.join(official_brands.keys())}\n")

    rows = []
    process_genuine_samples(official_brands, rows)
    process_suspicious_samples(official_brands, rows)

    sanity_check_genuine_rows(rows)

    os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)
    fieldnames = ["brand", "sample_id", "matched_brand", "orig_matched_brand", "abstain", "label"] + FEATURE_COLUMNS + ORIGINAL_STYLE_FEATURE_COLUMNS
    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    n_mismatched = sum(
        1 for r in rows if r["label"] == "impersonation" and r["matched_brand"] != r["brand"]
    )
    print(f"\nDone. Wrote {len(rows)} rows -> {OUTPUT_CSV}")
    print(f"Note: {n_mismatched} impersonation samples were matched to a DIFFERENT brand "
          f"than the one they targeted -- this is expected and informative, not an error; "
          f"it reflects the system's own brand-discovery process, same as live inference.")


if __name__ == "__main__":
    main()