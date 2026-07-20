"""
detector.py

The final, production-facing brand impersonation detector.

Given a URL, this script:
    1. Takes a live screenshot of the site (Playwright)
    2. Extracts its favicon, title, and domain
    3. Generates a CLIP embedding of the screenshot
    4. Finds the most visually similar official brand (nearest embedding)
    5. Computes the full 4-signal feature vector against that brand
    6. Runs the trained classifier to predict Genuine vs. Impersonation
    7. Prints a clean, boss-friendly result — no raw similarity scores shown

Run:
    python detector.py https://www.amazon.in
    python detector.py https://goog1e-login.xyz
"""

import json
import os
import sys
import tempfile
from urllib.parse import urljoin, urlparse

import clip
import joblib
import numpy as np
import pandas as pd
import requests
import torch
from PIL import Image
from playwright.sync_api import sync_playwright

from feature_utils import (
    clip_similarity,
    domain_similarity,
    favicon_similarity,
    title_similarity,
)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)  # code/ -> project root

OFFICIAL_DIR = os.path.join(PROJECT_ROOT, "dataset", "official")
EMBEDDINGS_DIR = os.path.join(PROJECT_ROOT, "embeddings")
MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "detector_model.pkl")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
FEATURE_COLUMNS = ["screenshot_sim", "favicon_sim", "title_sim", "domain_sim"]


# ---------------------------------------------------------------------------
# Loading reference data / model (done once)
# ---------------------------------------------------------------------------
def load_clip_model():
    model, preprocess = clip.load("ViT-B/32", device=DEVICE)
    return model, preprocess


def load_official_brands():
    """Loads every official brand's reference embedding, favicon, title, domain."""
    brands = {}
    if not os.path.isdir(OFFICIAL_DIR):
        raise FileNotFoundError(f"{OFFICIAL_DIR} not found. Run collect_dataset.py first.")

    for brand in os.listdir(OFFICIAL_DIR):
        brand_dir = os.path.join(OFFICIAL_DIR, brand)
        meta_path = os.path.join(brand_dir, "meta.json")
        embedding_path = os.path.join(EMBEDDINGS_DIR, f"{brand}.npy")
        favicon_path = os.path.join(brand_dir, "favicon.png")

        if not (os.path.isdir(brand_dir) and os.path.exists(meta_path) and os.path.exists(embedding_path)):
            continue

        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)

        brands[brand] = {
            "domain": meta["domain"],
            "title": meta.get("title", ""),
            "favicon_path": favicon_path if os.path.exists(favicon_path) else None,
            "embedding": np.load(embedding_path),
        }
    return brands


def load_classifier():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"{MODEL_PATH} not found. Run train_model.py first.")
    return joblib.load(MODEL_PATH)


# ---------------------------------------------------------------------------
# Live capture of the target URL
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


def capture_target(url, workdir):
    """Screenshots the target URL and extracts favicon/title/domain."""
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

            # Dismiss common bot-walls / popups, same handling as collect_dataset.py
            try:
                continue_button = page.get_by_text("Continue shopping", exact=False)
                if continue_button.count() > 0:
                    continue_button.first.click(timeout=5000)
                    page.wait_for_load_state("load", timeout=15000)
                    page.wait_for_timeout(3000)
            except Exception:
                pass

            try:
                page.keyboard.press("Escape")
                page.wait_for_timeout(1000)

                close_button = page.locator(
                    "button[aria-label='Close'], "
                    "span[role='button']:has-text('✕'), "
                    "img[alt='Close']"
                )
                if close_button.count() > 0 and close_button.first.is_visible():
                    close_button.first.click(timeout=3000)
                    page.wait_for_timeout(1000)
            except Exception:
                pass

            title = page.title()
            domain = urlparse(url).netloc or url

            screenshot_path = os.path.join(workdir, "target_homepage.png")
            page.screenshot(path=screenshot_path, full_page=False)

            favicon_url = find_favicon_url(page, url)
            favicon_path = os.path.join(workdir, "target_favicon.png")
            favicon_saved = False
            try:
                resp = requests.get(favicon_url, timeout=10)
                if resp.status_code == 200 and len(resp.content) > 0:
                    with open(favicon_path, "wb") as f:
                        f.write(resp.content)
                    favicon_saved = True
            except requests.RequestException:
                pass

        finally:
            browser.close()

    return {
        "title": title,
        "domain": domain,
        "screenshot_path": screenshot_path,
        "favicon_path": favicon_path if favicon_saved else None,
    }


# ---------------------------------------------------------------------------
# Core detection logic
# ---------------------------------------------------------------------------
def get_clip_embedding(model, preprocess, image_path):
    image = preprocess(Image.open(image_path).convert("RGB")).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        embedding = model.encode_image(image)
    return embedding.cpu().numpy().flatten()


def find_closest_brand(target_embedding, official_brands):
    """Finds which official brand this screenshot visually resembles most."""
    best_brand = None
    best_score = -1.0
    for brand, data in official_brands.items():
        score = clip_similarity(target_embedding, data["embedding"])
        if score > best_score:
            best_score = score
            best_brand = brand
    return best_brand, best_score


def load_resources():
    """
    Loads everything the detector needs once: the CLIP model, all official
    brand reference data, and the trained classifier. Call this once (e.g.
    at API startup) and pass the result into detect() for every request —
    avoids reloading CLIP on every single call.
    """
    clip_model, clip_preprocess = load_clip_model()
    official_brands = load_official_brands()
    classifier = load_classifier()
    return {
        "clip_model": clip_model,
        "clip_preprocess": clip_preprocess,
        "official_brands": official_brands,
        "classifier": classifier,
    }


def detect(url, resources=None):
    """
    Runs the full detection pipeline on a URL.

    If `resources` is provided (from load_resources()), it's reused —
    otherwise everything is loaded fresh for this single call (used by the
    command-line entry point below).
    """
    owns_resources = resources is None
    if owns_resources:
        resources = load_resources()

    clip_model = resources["clip_model"]
    clip_preprocess = resources["clip_preprocess"]
    official_brands = resources["official_brands"]
    classifier = resources["classifier"]

    with tempfile.TemporaryDirectory() as workdir:
        target = capture_target(url, workdir)
        target_embedding = get_clip_embedding(clip_model, clip_preprocess, target["screenshot_path"])

        matched_brand, screenshot_sim = find_closest_brand(target_embedding, official_brands)
        reference = official_brands[matched_brand]

        favicon_sim = 0.0
        if target["favicon_path"] and reference["favicon_path"]:
            favicon_sim = favicon_similarity(target["favicon_path"], reference["favicon_path"])

        title_sim = title_similarity(target["title"], reference["title"])
        domain_sim = domain_similarity(target["domain"], reference["domain"])

        features = pd.DataFrame(
            [[screenshot_sim, favicon_sim, title_sim, domain_sim]],
            columns=FEATURE_COLUMNS,
        )
        prediction = classifier.predict(features)[0]  # 1 = genuine, 0 = impersonation
        probabilities = classifier.predict_proba(features)[0]
        confidence = probabilities[prediction] * 100

        return {
            "url": url,
            "brand": matched_brand.capitalize(),
            "prediction": "Genuine Website" if prediction == 1 else "Brand Impersonation Detected",
            "confidence": round(float(confidence), 2),
        }


def print_result(result):
    print("\nWebsite :")
    print(result["url"])
    print("\nBrand :")
    print(result["brand"])
    print("\nPrediction :")
    print(result["prediction"])
    print("\nConfidence :")
    print(f"{result['confidence']}%\n")


def main():
    if len(sys.argv) < 2:
        print("Usage: python detector.py <url>")
        print("Example: python detector.py https://www.amazon.in")
        sys.exit(1)

    url = sys.argv[1]
    result = detect(url)
    print_result(result)


if __name__ == "__main__":
    main()

