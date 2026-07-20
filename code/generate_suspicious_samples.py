"""
generate_suspicious_samples.py

Generates synthetic "brand impersonation" samples for training/testing,
entirely offline — no real phishing sites are visited or scraped.

For every official brand, this creates N fake variants under:
    dataset/suspicious/<brand>_fake_<i>/
        homepage.png   (visually distorted copy of the real homepage)
        favicon.png    (visually distorted copy of the real favicon)
        meta.json      (typosquat domain + altered title)

This gives us paired genuine-vs-impersonation data to engineer features from
and train a classifier on, without touching any external dataset.

Run:
    python generate_suspicious_samples.py
"""

import json
import os
import random

from PIL import Image, ImageEnhance, ImageFilter, ImageDraw, ImageFont

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)  # code/ -> project root

OFFICIAL_DIR = os.path.join(PROJECT_ROOT, "dataset", "official")
SUSPICIOUS_DIR = os.path.join(PROJECT_ROOT, "dataset", "suspicious")
VARIANTS_PER_BRAND = 5

os.makedirs(SUSPICIOUS_DIR, exist_ok=True)

random.seed(42)  # reproducible dataset


# ---------------------------------------------------------------------------
# Typosquat domain generation
# ---------------------------------------------------------------------------
HOMOGLYPHS = {
    "o": ["0"],
    "l": ["1", "i"],
    "i": ["1", "l"],
    "e": ["3"],
    "a": ["4"],
    "s": ["5"],
}

SUSPICIOUS_TLDS = [".xyz", ".top", ".info", ".online", ".support", ".site"]
SUSPICIOUS_SUFFIXES = ["-login", "-verify", "-secure", "-account", "-support", "-update"]


def homoglyph_swap(name):
    """Replaces one random eligible character with a lookalike character."""
    eligible = [i for i, ch in enumerate(name) if ch in HOMOGLYPHS]
    if not eligible:
        return name
    idx = random.choice(eligible)
    ch = name[idx]
    replacement = random.choice(HOMOGLYPHS[ch])
    return name[:idx] + replacement + name[idx + 1:]


def generate_typosquat_domain(real_domain):
    """
    Generates a realistic-looking typosquat domain from a real one.
    E.g. 'amazon.in' -> 'arnazon-login.xyz', 'amaz0n.in', etc.
    """
    if "." in real_domain:
        name, _, tld = real_domain.partition(".")
    else:
        name, tld = real_domain, "com"

    strategy = random.choice(["homoglyph", "suffix", "tld_swap", "hyphen_insert"])

    if strategy == "homoglyph":
        fake_name = homoglyph_swap(name)
        fake_domain = f"{fake_name}.{tld}"
    elif strategy == "suffix":
        fake_domain = f"{name}{random.choice(SUSPICIOUS_SUFFIXES)}{random.choice(SUSPICIOUS_TLDS)}"
    elif strategy == "tld_swap":
        fake_domain = f"{name}{random.choice(SUSPICIOUS_TLDS)}"
    else:  # hyphen_insert
        mid = len(name) // 2
        fake_domain = f"{name[:mid]}-{name[mid:]}{random.choice(SUSPICIOUS_TLDS)}"

    return fake_domain


FAKE_TITLE_TEMPLATES = [
    "{brand} - Verify Your Account",
    "{brand} Sign In - Security Check",
    "{brand} Account Update Required",
    "Welcome to {brand} - Confirm Details",
    "{brand} Customer Support Login",
]


def generate_fake_title(brand):
    template = random.choice(FAKE_TITLE_TEMPLATES)
    return template.format(brand=brand.capitalize())


# ---------------------------------------------------------------------------
# Visual distortion (simulates an imperfect clone)
# ---------------------------------------------------------------------------
def distort_image(image_path, save_path, intensity="medium"):
    """
    Applies a random combination of visual distortions to simulate a
    cloned-but-imperfect impersonation asset (screenshot or favicon).
    """
    try:
        img = Image.open(image_path).convert("RGB")
    except (FileNotFoundError, OSError):
        return False

    # Random slight resize (simulates a re-hosted/re-scaled asset)
    scale = random.uniform(0.92, 1.08)
    new_size = (max(1, int(img.width * scale)), max(1, int(img.height * scale)))
    img = img.resize(new_size)

    # Random color/brightness/contrast shift
    img = ImageEnhance.Color(img).enhance(random.uniform(0.7, 1.3))
    img = ImageEnhance.Brightness(img).enhance(random.uniform(0.85, 1.15))
    img = ImageEnhance.Contrast(img).enhance(random.uniform(0.85, 1.15))

    # Slight blur (simulates compression/re-saving)
    if random.random() < 0.6:
        img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.3, 1.2)))

    # Occasionally overlay a fake "Verify Now" banner (common in real phishing pages)
    if intensity == "high" and random.random() < 0.5:
        draw = ImageDraw.Draw(img)
        banner_height = max(30, img.height // 15)
        draw.rectangle(
            [(0, 0), (img.width, banner_height)],
            fill=(200, 30, 30),
        )
        try:
            font = ImageFont.load_default()
            draw.text((10, banner_height // 4), "ACCOUNT VERIFICATION REQUIRED", fill=(255, 255, 255), font=font)
        except Exception:
            pass

    img.save(save_path)
    return True


# ---------------------------------------------------------------------------
# Main generation loop
# ---------------------------------------------------------------------------
def generate_for_brand(brand):
    official_dir = os.path.join(OFFICIAL_DIR, brand)
    meta_path = os.path.join(official_dir, "meta.json")
    homepage_path = os.path.join(official_dir, "homepage.png")
    favicon_path = os.path.join(official_dir, "favicon.png")

    if not os.path.exists(meta_path):
        print(f"[!] Skipping {brand}: no official meta.json found. Run collect_dataset.py first.")
        return

    with open(meta_path, "r", encoding="utf-8") as f:
        official_meta = json.load(f)

    real_domain = official_meta["domain"]

    for i in range(1, VARIANTS_PER_BRAND + 1):
        fake_dir = os.path.join(SUSPICIOUS_DIR, f"{brand}_fake_{i}")
        os.makedirs(fake_dir, exist_ok=True)

        intensity = random.choice(["medium", "high"])

        # Distort homepage screenshot
        distort_image(
            homepage_path,
            os.path.join(fake_dir, "homepage.png"),
            intensity=intensity,
        )

        # Distort favicon (if the official one exists)
        favicon_saved = False
        if os.path.exists(favicon_path):
            favicon_saved = distort_image(
                favicon_path,
                os.path.join(fake_dir, "favicon.png"),
                intensity="medium",
            )

        fake_domain = generate_typosquat_domain(real_domain)
        fake_title = generate_fake_title(brand)

        meta = {
            "brand_impersonated": brand,
            "real_domain": real_domain,
            "domain": fake_domain,
            "url": f"https://{fake_domain}",
            "title": fake_title,
            "favicon_saved": favicon_saved,
            "label": "impersonation",  # ground-truth label for training
        }
        with open(os.path.join(fake_dir, "meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

        print(f"[+] Generated {fake_dir} -> domain={fake_domain}, title=\"{fake_title}\"")


def main():
    if not os.path.isdir(OFFICIAL_DIR):
        print("[!] dataset/official not found. Run collect_dataset.py first.")
        return

    brands = [
        name for name in os.listdir(OFFICIAL_DIR)
        if os.path.isdir(os.path.join(OFFICIAL_DIR, name))
    ]

    if not brands:
        print("[!] No official brand folders found. Run collect_dataset.py first.")
        return

    print(f"Generating {VARIANTS_PER_BRAND} suspicious variants for: {', '.join(brands)}\n")

    for brand in brands:
        generate_for_brand(brand)

    print("\nDone. Suspicious (impersonation) samples created under dataset/suspicious/")


if __name__ == "__main__":
    main()

