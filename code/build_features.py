"""
build_features.py

Computes the full feature vector for every sample (genuine official homepages
AND synthetic impersonation samples), comparing each against its claimed
brand's official reference data.

Features computed per sample:
    - screenshot_sim : CLIP cosine similarity of homepage screenshots
    - favicon_sim     : perceptual hash similarity of favicons
    - title_sim       : text similarity of page titles
    - domain_sim      : string similarity of domains

Output:
    dataset/features.csv
    Columns: brand, sample_id, screenshot_sim, favicon_sim, title_sim,
             domain_sim, label

Run:
    python build_features.py
"""

import csv
import json
import os

import clip
import numpy as np
import torch
from PIL import Image

from feature_utils import (
    favicon_similarity,
    title_similarity,
    domain_similarity,
    clip_similarity,
)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)  # code/ -> project root

OFFICIAL_DIR = os.path.join(PROJECT_ROOT, "dataset", "official")
SUSPICIOUS_DIR = os.path.join(PROJECT_ROOT, "dataset", "suspicious")
EMBEDDINGS_DIR = os.path.join(PROJECT_ROOT, "embeddings")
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


def load_official_reference(brand):
    """Loads everything we need to compare against for a given official brand."""
    brand_dir = os.path.join(OFFICIAL_DIR, brand)
    meta_path = os.path.join(brand_dir, "meta.json")
    favicon_path = os.path.join(brand_dir, "favicon.png")
    embedding_path = os.path.join(EMBEDDINGS_DIR, f"{brand}.npy")

    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    embedding = np.load(embedding_path) if os.path.exists(embedding_path) else None
    favicon_exists = os.path.exists(favicon_path)

    return {
        "domain": meta["domain"],
        "title": meta.get("title", ""),
        "favicon_path": favicon_path if favicon_exists else None,
        "embedding": embedding,
    }


def compute_features_for_sample(sample_dir, sample_domain, sample_title, reference):
    """Computes the 4-signal feature vector for one sample vs. its brand reference."""
    homepage_path = os.path.join(sample_dir, "homepage.png")
    favicon_path = os.path.join(sample_dir, "favicon.png")

    # Screenshot similarity (CLIP)
    screenshot_sim = 0.0
    if os.path.exists(homepage_path) and reference["embedding"] is not None:
        sample_embedding = get_clip_embedding(homepage_path)
        screenshot_sim = clip_similarity(sample_embedding, reference["embedding"])

    # Favicon similarity
    favicon_sim = 0.0
    if os.path.exists(favicon_path) and reference["favicon_path"]:
        favicon_sim = favicon_similarity(favicon_path, reference["favicon_path"])

    # Title similarity
    title_sim = title_similarity(sample_title, reference["title"])

    # Domain similarity
    domain_sim = domain_similarity(sample_domain, reference["domain"])

    return screenshot_sim, favicon_sim, title_sim, domain_sim


def process_genuine_samples(references, rows):
    """Genuine samples: the official homepage compared against itself."""
    for brand, reference in references.items():
        brand_dir = os.path.join(OFFICIAL_DIR, brand)
        screenshot_sim, favicon_sim, title_sim, domain_sim = compute_features_for_sample(
            brand_dir, reference["domain"], reference["title"], reference
        )
        rows.append({
            "brand": brand,
            "sample_id": f"{brand}_genuine",
            "screenshot_sim": screenshot_sim,
            "favicon_sim": favicon_sim,
            "title_sim": title_sim,
            "domain_sim": domain_sim,
            "label": "genuine",
        })
        print(f"[genuine]      {brand:10s} -> screenshot={screenshot_sim:.3f} favicon={favicon_sim:.3f} "
              f"title={title_sim:.3f} domain={domain_sim:.3f}")


def process_suspicious_samples(references, rows):
    """Impersonation samples: each fake variant compared against its real brand."""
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

        brand = meta["brand_impersonated"]
        if brand not in references:
            print(f"[!] Skipping {sample_name}: no official reference for brand '{brand}'")
            continue

        reference = references[brand]
        screenshot_sim, favicon_sim, title_sim, domain_sim = compute_features_for_sample(
            sample_dir, meta["domain"], meta["title"], reference
        )
        rows.append({
            "brand": brand,
            "sample_id": sample_name,
            "screenshot_sim": screenshot_sim,
            "favicon_sim": favicon_sim,
            "title_sim": title_sim,
            "domain_sim": domain_sim,
            "label": "impersonation",
        })
        print(f"[impersonation] {sample_name:20s} -> screenshot={screenshot_sim:.3f} favicon={favicon_sim:.3f} "
              f"title={title_sim:.3f} domain={domain_sim:.3f}")


def sanity_check_genuine_rows(rows):
    """
    A genuine sample is always compared against ITSELF, so every score
    should be very close to 1.0. If any score is suspiciously low, the
    data collection for that brand likely failed silently (missing
    screenshot/embedding/favicon/title) and needs to be re-checked.
    """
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
        print("\n[!] WARNING: some genuine samples have suspiciously low scores.")
        print("    A genuine sample compares a brand against ITSELF, so every score")
        print("    should be close to 1.0. A low score here usually means the data")
        print("    collection silently failed for that brand (missing screenshot,")
        print("    embedding, favicon, or title). Re-check that brand's folder under")
        print("    dataset/official/<brand>/ and consider re-running collect_dataset.py")
        print("    and generate_embeddings.py for it.\n")
        for brand, low_scores in problems:
            print(f"    - {brand}: broken signal(s) -> {', '.join(low_scores)}")
        print()


def main():
    if not os.path.isdir(OFFICIAL_DIR):
        print("[!] dataset/official not found. Run collect_dataset.py first.")
        return

    brands = [
        name for name in os.listdir(OFFICIAL_DIR)
        if os.path.isdir(os.path.join(OFFICIAL_DIR, name))
    ]

    print(f"Loading official references for: {', '.join(brands)}\n")
    references = {brand: load_official_reference(brand) for brand in brands}

    rows = []
    process_genuine_samples(references, rows)
    process_suspicious_samples(references, rows)

    sanity_check_genuine_rows(rows)

    os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)
    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["brand", "sample_id", "screenshot_sim", "favicon_sim",
                        "title_sim", "domain_sim", "label"],
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nDone. Wrote {len(rows)} rows -> {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
