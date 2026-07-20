"""
feature_utils.py

Reusable, brand-agnostic feature extraction functions used across the project:

    - favicon_similarity(path_a, path_b)      -> 0.0 (different) to 1.0 (identical)
    - title_similarity(title_a, title_b)      -> 0.0 to 1.0
    - domain_similarity(domain_a, domain_b)   -> 0.0 to 1.0
    - clip_similarity(embedding_a, embedding_b) -> 0.0 to 1.0

These are imported by compare.py and (later) detector.py so the scoring logic
lives in exactly one place.

Requires:
    pip install imagehash pillow python-Levenshtein numpy
"""

from urllib.parse import urlparse

import imagehash
import Levenshtein
import numpy as np
from PIL import Image


# ---------------------------------------------------------------------------
# Favicon similarity (perceptual hashing)
# ---------------------------------------------------------------------------
def favicon_similarity(path_a, path_b):
    """
    Compares two favicon images using perceptual hashing (pHash).
    Returns a similarity score between 0.0 (completely different) and 1.0 (identical).

    Works even if favicons are slightly different sizes/formats, unlike a raw
    pixel diff.
    """
    try:
        img_a = Image.open(path_a).convert("RGB")
        img_b = Image.open(path_b).convert("RGB")
    except (FileNotFoundError, OSError):
        return 0.0

    hash_a = imagehash.phash(img_a)
    hash_b = imagehash.phash(img_b)

    # phash difference: 0 = identical, max = 64 (for default hash_size=8)
    max_diff = len(hash_a.hash) ** 2  # = 64
    diff = hash_a - hash_b

    similarity = 1.0 - (diff / max_diff)
    return round(max(0.0, min(1.0, similarity)), 4)


# ---------------------------------------------------------------------------
# Title similarity (normalized Levenshtein)
# ---------------------------------------------------------------------------
def title_similarity(title_a, title_b):
    """
    Compares two page titles using normalized Levenshtein distance.
    Returns 0.0 to 1.0 (1.0 = identical titles).
    """
    a = (title_a or "").strip().lower()
    b = (title_b or "").strip().lower()

    if not a or not b:
        return 0.0

    distance = Levenshtein.distance(a, b)
    max_len = max(len(a), len(b))

    similarity = 1.0 - (distance / max_len)
    return round(max(0.0, min(1.0, similarity)), 4)


# ---------------------------------------------------------------------------
# Domain similarity (normalized Levenshtein on registrable domain)
# ---------------------------------------------------------------------------
def _extract_domain(url_or_domain):
    """Extracts just the netloc (e.g. 'goog1e-login.xyz') from a URL or raw domain."""
    if "://" in url_or_domain:
        return urlparse(url_or_domain).netloc.lower()
    return url_or_domain.lower().strip("/")


def domain_similarity(domain_a, domain_b):
    """
    Compares two domains using normalized Levenshtein distance.
    This is what catches typosquats like 'goog1e-login.xyz' vs 'google.com'.
    Returns 0.0 to 1.0 (1.0 = identical domain).
    """
    a = _extract_domain(domain_a)
    b = _extract_domain(domain_b)

    if not a or not b:
        return 0.0

    distance = Levenshtein.distance(a, b)
    max_len = max(len(a), len(b))

    similarity = 1.0 - (distance / max_len)
    return round(max(0.0, min(1.0, similarity)), 4)


# ---------------------------------------------------------------------------
# CLIP embedding similarity (cosine similarity)
# ---------------------------------------------------------------------------
def clip_similarity(embedding_a, embedding_b):
    """
    Cosine similarity between two CLIP embeddings, rescaled from [-1, 1] to [0, 1].
    """
    a = np.asarray(embedding_a, dtype=np.float32).flatten()
    b = np.asarray(embedding_b, dtype=np.float32).flatten()

    denom = (np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0:
        return 0.0

    cosine = float(np.dot(a, b) / denom)
    similarity = (cosine + 1.0) / 2.0
    return round(max(0.0, min(1.0, similarity)), 4)


if __name__ == "__main__":
    # Small self-test so you can sanity check this file in isolation
    print("domain_similarity('google.com', 'goog1e-login.xyz') =",
          domain_similarity("google.com", "goog1e-login.xyz"))
    print("domain_similarity('google.com', 'google.com') =",
          domain_similarity("google.com", "google.com"))
    print("title_similarity('Google', 'Google - Sign in') =",
          title_similarity("Google", "Google - Sign in"))