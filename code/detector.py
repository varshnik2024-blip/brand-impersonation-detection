"""
detector.py
-----------
Live, single-URL inference pipeline: given ANY URL, capture it the same way
collect_dataset.py captures known brands, run it through the same 4-channel
identity pipeline used for training (feature_pipeline.py), and produce a
verdict using the trained classifier (models/detector_model.pkl).

This replaces the original detector.py's find_closest_brand() (CLIP-only
brand matching) with the full multi-channel consistency mechanism, and adds
an explicit abstention path: if no channel is confident about anything, the
result is "INSUFFICIENT_CONFIDENCE" rather than a forced guess.
"""

import argparse
import json
import os
import re
import time
import uuid
from urllib.parse import urljoin, urlparse

import clip
import joblib
import numpy as np
import pandas as pd
import requests
import torch
from PIL import Image
from playwright.sync_api import sync_playwright

from feature_pipeline import compute_full_feature_vector, FEATURE_COLUMNS

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

OFFICIAL_DIR = os.path.join(PROJECT_ROOT, "dataset", "official")
MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "detector_model.pkl")
TEMP_DIR = os.path.join(PROJECT_ROOT, "temp_capture")

VISIBLE_TEXT_MAX_CHARS = 2000
GENUINE_THRESHOLD = 0.5  # classifier probability >= this => "GENUINE"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print(f"Loading CLIP model on {DEVICE}...")
MODEL, PREPROCESS = clip.load("ViT-B/32", device=DEVICE)

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"{MODEL_PATH} not found. Run collect_dataset.py -> generate_suspicious_samples.py "
        f"-> build_features.py -> train_model.py first."
    )
print(f"Loading trained classifier from {MODEL_PATH}...")
CLASSIFIER = joblib.load(MODEL_PATH)


def get_clip_embedding(image_path):
    """Generates a CLIP embedding for a single image (same as build_features.py)."""
    image = PREPROCESS(Image.open(image_path).convert("RGB")).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        embedding = MODEL.encode_image(image)
    return embedding.cpu().numpy().flatten()


# ---------------------------------------------------------------------------
# Page-capture helpers (mirrors collect_dataset.py's robustness handling --
# duplicated rather than imported, since a live target URL needs to be
# captured independently of the brands.csv-driven collection flow, and a
# phishing page can exhibit these SAME UI patterns -- bot walls, consent
# banners, popups -- that real brand sites do).
# ---------------------------------------------------------------------------
def find_favicon_url(page, base_url):
    icon_hrefs = page.eval_on_selector_all(
        "link[rel*='icon']",
        "elements => elements.map(el => el.getAttribute('href'))",
    )
    for href in icon_hrefs:
        if href:
            return urljoin(base_url, href)
    parsed = urlparse(base_url)
    return f"{parsed.scheme}://{parsed.netloc}/favicon.ico"


def download_favicon(favicon_url, save_path):
    try:
        resp = requests.get(favicon_url, timeout=10)
        if resp.status_code == 200 and len(resp.content) > 0:
            with open(save_path, "wb") as f:
                f.write(resp.content)
            return True
    except requests.RequestException as e:
        print(f"  [!] Favicon download failed: {e}")
    return False


def resolve_form_action(action_attr, base_url):
    if not action_attr or not action_attr.strip():
        return base_url
    return urljoin(base_url, action_attr.strip())


def extract_form_actions(page, base_url):
    try:
        raw_actions = page.eval_on_selector_all(
            "form",
            "forms => forms.map(f => f.getAttribute('action'))",
        )
    except Exception:
        return []
    return [resolve_form_action(action, base_url) for action in raw_actions]


def extract_visible_text(page, max_chars=VISIBLE_TEXT_MAX_CHARS):
    try:
        text = page.inner_text("body")
    except Exception:
        return ""
    collapsed = re.sub(r"\s+", " ", text).strip()
    return collapsed[:max_chars]


def capture_target(url):
    """
    Launches a headless browser, navigates to `url`, and extracts everything
    the multi-channel pipeline needs. Returns a `target` dict compatible
    with feature_pipeline.compute_full_feature_vector(), plus the temp
    session directory (so callers can inspect/clean up the saved
    screenshot/favicon afterward).
    """
    session_id = uuid.uuid4().hex[:10]
    session_dir = os.path.join(TEMP_DIR, session_id)
    os.makedirs(session_dir, exist_ok=True)

    title = ""
    favicon_saved = False
    visible_text = ""
    form_actions = []
    screenshot_path = os.path.join(session_dir, "homepage.png")
    favicon_path = os.path.join(session_dir, "favicon.png")

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(
            headless=True,
            args=["--disable-blink-features=AutomationControlled"],
        )
        page = browser.new_page(
            viewport={"width": 1366, "height": 768},
            user_agent=(
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
            ),
            locale="en-IN",
            extra_http_headers={"Accept-Language": "en-IN,en;q=0.9"},
        )
        page.add_init_script(
            "Object.defineProperty(navigator, 'webdriver', { get: () => undefined });"
        )

        try:
            try:
                page.goto(url, timeout=20000, wait_until="networkidle")
            except Exception:
                page.goto(url, timeout=45000, wait_until="load")
                page.wait_for_timeout(4000)

            # Bot-check interstitial (e.g. "Continue shopping")
            try:
                continue_button = page.get_by_text("Continue shopping", exact=False)
                if continue_button.count() > 0:
                    continue_button.first.click(timeout=5000)
                    page.wait_for_load_state("load", timeout=15000)
                    page.wait_for_timeout(3000)
            except Exception:
                pass

            page.wait_for_timeout(1500)

            # Cookie-consent banner (main page + any iframe)
            try:
                consent_clicked = False
                for frame in [page] + page.frames:
                    try:
                        consent_button = frame.get_by_role(
                            "button", name=re.compile(r"accept|agree|got it|allow all", re.IGNORECASE)
                        )
                        if consent_button.count() > 0 and consent_button.first.is_visible():
                            consent_button.first.click(timeout=5000)
                            page.wait_for_timeout(2000)
                            consent_clicked = True
                            break
                    except Exception:
                        continue
                if not consent_clicked:
                    consent_text = page.get_by_text(
                        re.compile(r"accept all|accept cookies|i agree", re.IGNORECASE)
                    )
                    if consent_text.count() > 0 and consent_text.first.is_visible():
                        consent_text.first.click(timeout=5000)
                        page.wait_for_timeout(2000)
            except Exception:
                pass

            # Login/signup popup overlay
            try:
                page.keyboard.press("Escape")
                page.wait_for_timeout(1000)
                close_button = page.locator(
                    "button[aria-label='Close'], span[role='button']:has-text('✕'), img[alt='Close']"
                )
                if close_button.count() > 0 and close_button.first.is_visible():
                    close_button.first.click(timeout=3000)
                    page.wait_for_timeout(1000)
            except Exception:
                pass

            title = page.title()
            if not title:
                page.wait_for_timeout(2000)
                title = page.title()

            page.screenshot(path=screenshot_path, full_page=False)

            favicon_url = find_favicon_url(page, url)
            favicon_saved = download_favicon(favicon_url, favicon_path)
            if not favicon_saved:
                parsed = urlparse(url)
                fallback_url = f"{parsed.scheme}://{parsed.netloc}/favicon.ico"
                if fallback_url != favicon_url:
                    favicon_saved = download_favicon(fallback_url, favicon_path)

            visible_text = extract_visible_text(page)
            form_actions = extract_form_actions(page, url)

        except Exception as e:
            print(f"[!] Error capturing {url}: {e}")
        finally:
            browser.close()

    target = {
        "screenshot_path": screenshot_path if os.path.exists(screenshot_path) else None,
        "favicon_path": favicon_path if favicon_saved else None,
        "title": title,
        "domain": url,
        "visible_text": visible_text,
        "form_actions": form_actions,
    }
    return target, session_dir


def load_official_brands():
    """
    Loads every official brand's reference data, computing embeddings FRESH
    from the current homepage.png (same fix as build_features.py -- avoids
    the stale-cache bug where a cached .npy embedding could represent an
    older, different version of a brand's homepage).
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


def detect(url, official_brands=None):
    """
    Full pipeline for a single URL: capture -> embed -> multi-channel
    features -> classify -> verdict. Returns a rich result dict (not just a
    label), including the per-channel vote breakdown so a caller (the API,
    the frontend, a human analyst) can see WHY a verdict was reached, not
    just what it was.

    `official_brands` can be pre-loaded and passed in (e.g. by app.py, once
    at server startup) to avoid recomputing all 19 reference embeddings on
    every single request -- computing them fresh only makes sense for
    brands, not for every incoming URL.
    """
    start_time = time.time()

    if official_brands is None:
        official_brands = load_official_brands()

    if not url.startswith(("http://", "https://")):
        url = f"https://{url}"

    target, session_dir = capture_target(url)

    embedding = get_clip_embedding(target["screenshot_path"]) if target["screenshot_path"] else None

    features, matched_brand, consistency = compute_full_feature_vector(
        target, official_brands, target_embedding=embedding
    )

    feature_row = pd.DataFrame([[features[col] for col in FEATURE_COLUMNS]], columns=FEATURE_COLUMNS)
    genuine_probability = float(CLASSIFIER.predict_proba(feature_row)[0][1])

    abstain = consistency["abstain"]
    if abstain:
        verdict = "INSUFFICIENT_CONFIDENCE"
        confidence = consistency["max_channel_confidence"]
    elif genuine_probability >= GENUINE_THRESHOLD:
        verdict = "GENUINE"
        confidence = genuine_probability
    else:
        verdict = "IMPERSONATION"
        confidence = 1.0 - genuine_probability

    elapsed_seconds = round(time.time() - start_time, 3)

    result = {
        "url": url,
        "matched_brand": matched_brand,
        "verdict": verdict,
        "confidence": round(confidence, 4),
        "genuine_probability": round(genuine_probability, 4),
        "abstain": abstain,
        "identity_consistency_score": features["identity_consistency_score"],
        "max_channel_confidence": features["max_channel_confidence"],
        "is_idn": bool(features["is_idn"]),
        "idn_gap": features["idn_gap"],
        "has_form": bool(features["has_form"]),
        "channel_votes": {
            name: {"brand": brand, "score": round(score, 4)}
            for name, (brand, score) in consistency["channel_votes"].items()
        },
        "features": features,
        "screenshot_path": target["screenshot_path"],
        "detection_time_seconds": elapsed_seconds,
    }
    return result


def print_result(result):
    print(f"\nURL checked:        {result['url']}")
    print(f"Matched brand:      {result['matched_brand']}")
    print(f"Verdict:            {result['verdict']}  (confidence: {result['confidence']:.1%})")
    if result["abstain"]:
        print("  [!] Abstained: no channel reached the minimum confidence to trust a verdict.")
    if result["is_idn"]:
        print(f"  [!] Domain uses IDN/punycode encoding -- possible homograph attack (idn_gap={result['idn_gap']:.3f})")
    print(f"Identity consistency score: {result['identity_consistency_score']:.3f}")
    print("Per-channel votes (brand, confidence):")
    for channel, vote in result["channel_votes"].items():
        brand = vote["brand"] if vote["brand"] else "(no confident opinion)"
        print(f"  {channel:8s}: {brand} ({vote['score']:.3f})")
    print(f"Detection time: {result['detection_time_seconds']:.3f}s")


def main():
    parser = argparse.ArgumentParser(description="Check a URL for brand impersonation.")
    parser.add_argument("url", help="URL to check, e.g. https://example.com or example.com")
    args = parser.parse_args()

    result = detect(args.url)
    print_result(result)


if __name__ == "__main__":
    main()