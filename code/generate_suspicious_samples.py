import json
import os
import random
import shutil
from urllib.parse import urlparse, urlunparse

import idna
from PIL import Image, ImageEnhance, ImageFilter, ImageDraw, ImageFont

from domain_canonicalize import CONFUSABLES

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)  # code/ -> project root

OFFICIAL_DIR = os.path.join(PROJECT_ROOT, "dataset", "official")
SUSPICIOUS_DIR = os.path.join(PROJECT_ROOT, "dataset", "suspicious")

os.makedirs(SUSPICIOUS_DIR, exist_ok=True)

random.seed(42)  # reproducible dataset

# ---------------------------------------------------------------------------
# WHY THIS FILE CHANGED
# ---------------------------------------------------------------------------
# The original version only ever produced ONE kind of fake: an ASCII
# typosquat domain + a distorted screenshot, always internally consistent
# (fake domain hosts a fake title, fake form points to the fake domain
# itself, etc). That's realistic for the simplest phishing kits, but it
# never gives the model an example of the specific pattern the new
# Cross-Signal Identity Consistency mechanism (consistency.py) was built to
# catch: evidence that agrees on SOME channels but not others.
#
# This version generates FOUR distinct attack types per brand, each
# exercising a different part of the new feature set:
#
#   1. typosquat_visual_clone   - the original behavior (ASCII typosquat +
#                                  distorted image, internally consistent)
#   2. idn_homograph             - a REAL Unicode-confusable domain, punycode
#                                  -encoded exactly as it would appear on the
#                                  wire, exercising is_idn / idn_gap
#   3. form_exfiltration_mismatch- visually + textually consistent, but the
#                                  login form posts to an unrelated
#                                  attacker-controlled domain, exercising
#                                  form_brand_sim / has_form
#   4. cross_brand_asset_reuse   - reuses ANOTHER brand's screenshot/favicon
#                                  while domain/title/text claim to be THIS
#                                  brand, exercising identity_consistency_score
#                                  directly (visual channel disagrees with
#                                  domain/text channels)
# ---------------------------------------------------------------------------

ATTACK_TYPES = [
    "typosquat_visual_clone",
    "typosquat_visual_clone",
    "idn_homograph",
    "form_exfiltration_mismatch",
    "cross_brand_asset_reuse",
]


# ---------------------------------------------------------------------------
# ASCII typosquat domain generation (unchanged from the original system)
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

# Real credential-exfiltration destinations are, by design, unrelated to
# ANY brand -- attacker infrastructure a stolen-form kit posts to.
EXFIL_DOMAIN_POOL = [
    "secure-data-verify.ru", "account-check-service.top", "user-auth-portal.xyz",
    "login-session-check.online", "verify-now-service.support", "data-sync-portal.site",
]

FAKE_TITLE_TEMPLATES = [
    "{brand} - Verify Your Account",
    "{brand} Sign In - Security Check",
    "{brand} Account Update Required",
    "Welcome to {brand} - Confirm Details",
    "{brand} Customer Support Login",
]

FAKE_VISIBLE_TEXT_TEMPLATES = [
    "Welcome back. Sign in to your {brand} account to continue. Enter your email and password below.",
    "{brand} Security Alert: We noticed unusual activity. Please verify your identity to keep your account safe.",
    "Your {brand} account requires action. Confirm your details below to avoid suspension.",
    "{brand} Customer Portal. Please log in to manage your account and view recent activity.",
]

# Reverse of domain_canonicalize.CONFUSABLES, restricted to genuine
# non-ASCII look-alike characters (Cyrillic/Greek), so this generator
# produces REAL homograph attacks -- not digit substitutions, which
# homoglyph_swap() below already covers separately.
#
# IMPORTANT: only LOWERCASE candidates are kept. IDNA2008 (enforced
# strictly by the `idna` package, matching real-world domain registries)
# rejects uppercase and fullwidth Unicode letters as valid label
# characters -- which is also exactly why real-world homograph attacks in
# the wild are always registered using lowercase look-alikes. Keeping
# uppercase/fullwidth candidates here would just produce encode failures.
REVERSE_CONFUSABLES = {}
for unicode_char, latin_char in CONFUSABLES.items():
    if latin_char.isalpha() and ord(unicode_char) > 127 and unicode_char.islower():
        REVERSE_CONFUSABLES.setdefault(latin_char, []).append(unicode_char)


def homoglyph_swap(name):
    """Replaces one random eligible character with a digit lookalike character."""
    eligible = [i for i, ch in enumerate(name) if ch in HOMOGLYPHS]
    if not eligible:
        return name
    idx = random.choice(eligible)
    ch = name[idx]
    replacement = random.choice(HOMOGLYPHS[ch])
    return name[:idx] + replacement + name[idx + 1:]


def generate_typosquat_domain(real_domain):
    """
    Generates a realistic-looking ASCII typosquat domain from a real one.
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


def generate_idn_homograph_domain(real_domain, max_attempts=8):
    """
    Generates a GENUINE Unicode-homograph domain: substitutes one or two
    Latin characters in the real domain's name with a visually-identical
    character from another script (Cyrillic/Greek), then encodes the
    result to real punycode -- exactly the wire format ("xn--...") a
    browser would actually receive for a real IDN homograph attack.

    Some individual character COMBINATIONS can still fail IDNA2008's
    stricter contextual rules even after filtering to lowercase-only
    candidates (e.g. certain script-mixing or bidi rules depend on the
    full label, not just one character). Rather than giving up on the
    first failure, this retries with a different random substitution up
    to `max_attempts` times before falling back to an ASCII typosquat --
    mirroring how real attacker tooling would simply try another
    look-alike character if one doesn't register cleanly.
    """
    if "." in real_domain:
        name, _, tld = real_domain.partition(".")
    else:
        name, tld = real_domain, "com"

    eligible_positions = [i for i, ch in enumerate(name) if ch in REVERSE_CONFUSABLES]
    if not eligible_positions:
        return generate_typosquat_domain(real_domain)

    for _ in range(max_attempts):
        num_subs = random.choice([1, 1, 2])
        positions = random.sample(eligible_positions, min(num_subs, len(eligible_positions)))

        chars = list(name)
        for pos in positions:
            chars[pos] = random.choice(REVERSE_CONFUSABLES[chars[pos]])
        unicode_name = "".join(chars)

        try:
            punycode_label = idna.encode(unicode_name).decode("ascii")
            return f"{punycode_label}.{tld}"
        except (idna.IDNAError, UnicodeError):
            continue  # this particular substitution didn't encode cleanly -- try another

    # Every attempt failed (rare) -- fall back to an ASCII typosquat rather
    # than crash dataset generation.
    return generate_typosquat_domain(real_domain)


def generate_exfil_domain():
    """A domain unrelated to any brand -- simulates attacker infrastructure."""
    return random.choice(EXFIL_DOMAIN_POOL)


def generate_fake_title(brand):
    template = random.choice(FAKE_TITLE_TEMPLATES)
    return template.format(brand=brand.capitalize())


def generate_fake_visible_text(brand):
    template = random.choice(FAKE_VISIBLE_TEXT_TEMPLATES)
    return template.format(brand=brand.capitalize())


# ---------------------------------------------------------------------------
# Visual distortion (simulates an imperfect clone) -- unchanged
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

    scale = random.uniform(0.92, 1.08)
    new_size = (max(1, int(img.width * scale)), max(1, int(img.height * scale)))
    img = img.resize(new_size)

    img = ImageEnhance.Color(img).enhance(random.uniform(0.7, 1.3))
    img = ImageEnhance.Brightness(img).enhance(random.uniform(0.85, 1.15))
    img = ImageEnhance.Contrast(img).enhance(random.uniform(0.85, 1.15))

    if random.random() < 0.6:
        img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.3, 1.2)))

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

def rewrite_form_actions_to_fake_domain(source_form_actions, fake_domain):
    """
    Rewrites each of the visual source's REAL form action URLs to point at
    the fake domain instead, keeping the path unchanged -- simulating "the
    same page, now served from the fake domain."

    Used instead of always injecting a synthetic login form, which was
    found (via testing) to create a severe, unrealistic confound: EVERY
    synthetic fake had has_form=1, while genuine sites are a natural mix
    (many brand homepages don't show a login form at all), causing the
    classifier to spuriously associate "has a form" with "fake" for
    reasons having nothing to do with real phishing behavior -- to the
    point of misclassifying a perfect genuine self-comparison.
    """
    rewritten = []
    for action in source_form_actions:
        parsed = urlparse(action)
        rewritten.append(urlunparse(parsed._replace(netloc=fake_domain)))
    return rewritten
# ---------------------------------------------------------------------------
# Per-attack-type sample construction
# ---------------------------------------------------------------------------
def load_brand_meta(brand):
    meta_path = os.path.join(OFFICIAL_DIR, brand, "meta.json")
    with open(meta_path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_sample(fake_dir, attack_type, target_brand, target_meta, visual_source_brand, all_brands):
    """
    Constructs one suspicious sample directory according to `attack_type`.

    target_brand / target_meta : the brand whose DOMAIN and TEXT the fake
        claims to be (this is the ground-truth label used for training).
    visual_source_brand : the brand whose SCREENSHOT/FAVICON assets are
        used. Equal to target_brand for every attack type except
        cross_brand_asset_reuse, where a genuinely different brand's visual
        assets are reused -- this is precisely what stresses the identity
        consistency mechanism.
    """
    real_domain = target_meta["domain"]
    visual_source_dir = os.path.join(OFFICIAL_DIR, visual_source_brand)
    homepage_src = os.path.join(visual_source_dir, "homepage.png")
    favicon_src = os.path.join(visual_source_dir, "favicon.png")

    intensity = "high" if attack_type == "form_exfiltration_mismatch" else random.choice(["medium", "high"])
    distort_image(homepage_src, os.path.join(fake_dir, "homepage.png"), intensity=intensity)

    favicon_saved = False
    if os.path.exists(favicon_src):
        favicon_saved = distort_image(favicon_src, os.path.join(fake_dir, "favicon.png"), intensity="medium")

    fake_title = generate_fake_title(target_brand)
    fake_visible_text = generate_fake_visible_text(target_brand)

    if attack_type == "idn_homograph":
        fake_domain = generate_idn_homograph_domain(real_domain)
    else:
        fake_domain = generate_typosquat_domain(real_domain)

    if attack_type == "form_exfiltration_mismatch":
        form_actions = [f"https://{generate_exfil_domain()}/collect"]
    else:
        # Faithfully mirror the visual source's REAL form situation (see
        # rewrite_form_actions_to_fake_domain docstring for why this matters).
        # If the source brand's real homepage had no form, the clone
        # correctly has none either -- it doesn't spontaneously gain one.
        source_meta_path = os.path.join(OFFICIAL_DIR, visual_source_brand, "meta.json")
        source_form_actions = []
        if os.path.exists(source_meta_path):
            with open(source_meta_path, "r", encoding="utf-8") as f:
                source_meta = json.load(f)
            source_form_actions = source_meta.get("form_actions", [])
        form_actions = rewrite_form_actions_to_fake_domain(source_form_actions, fake_domain)

    meta = {
        "brand_impersonated": target_brand,
        "visual_source_brand": visual_source_brand,
        "attack_type": attack_type,
        "real_domain": real_domain,
        "domain": fake_domain,
        "url": f"https://{fake_domain}",
        "title": fake_title,
        "visible_text": fake_visible_text,
        "form_actions": form_actions,
        "favicon_saved": favicon_saved,
        "label": "impersonation",
    }
    with open(os.path.join(fake_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    return meta


# ---------------------------------------------------------------------------
# Main generation loop
# ---------------------------------------------------------------------------
def generate_for_brand(brand, all_brands):
    meta_path = os.path.join(OFFICIAL_DIR, brand, "meta.json")
    if not os.path.exists(meta_path):
        print(f"[!] Skipping {brand}: no official meta.json found. Run collect_dataset.py first.")
        return

    target_meta = load_brand_meta(brand)

    other_brands = [b for b in all_brands if b != brand]

    for i, attack_type in enumerate(ATTACK_TYPES, start=1):
        fake_dir = os.path.join(SUSPICIOUS_DIR, f"{brand}_fake_{i}_{attack_type}")
        os.makedirs(fake_dir, exist_ok=True)

        if attack_type == "cross_brand_asset_reuse" and other_brands:
            visual_source_brand = random.choice(other_brands)
        else:
            visual_source_brand = brand

        meta = build_sample(fake_dir, attack_type, brand, target_meta, visual_source_brand, all_brands)

        visual_note = (
            f" (visuals reused from '{visual_source_brand}')"
            if visual_source_brand != brand else ""
        )
        print(f"[+] {fake_dir}\n      attack_type={attack_type}{visual_note}, "
              f"domain={meta['domain']}, title=\"{meta['title']}\"")


def main():
    if not os.path.isdir(OFFICIAL_DIR):
        print("[!] dataset/official not found. Run collect_dataset.py first.")
        return

        # IMPORTANT FIX: clear any previously-generated suspicious samples first.
    # Without this, re-running the script leaves OLD sample folders (e.g. a
    # prior run's or the original repo's committed "amazon_fake_1") sitting
    # alongside the newly-generated ones (e.g. "amazon_fake_1_typosquat_
    # visual_clone"), silently doubling the dataset with stale duplicates.
    # These are fully synthetic, regenerable files -- safe to wipe and
    # regenerate from scratch every run, which is what a reproducible
    # dataset-generation script should do.
    if os.path.isdir(SUSPICIOUS_DIR):
        print(f"[i] Clearing existing {SUSPICIOUS_DIR} before regenerating...")
        shutil.rmtree(SUSPICIOUS_DIR)
    os.makedirs(SUSPICIOUS_DIR, exist_ok=True)

    
    brands = sorted(
        name for name in os.listdir(OFFICIAL_DIR)
        if os.path.isdir(os.path.join(OFFICIAL_DIR, name))
    )

    if not brands:
        print("[!] No official brand folders found. Run collect_dataset.py first.")
        return

    if len(brands) < 2:
        print("[!] Need at least 2 brands for cross_brand_asset_reuse samples to be meaningful.")

    print(f"Generating {len(ATTACK_TYPES)} suspicious variants per brand "
          f"({', '.join(sorted(set(ATTACK_TYPES)))}) for: {', '.join(brands)}\n")

    for brand in brands:
        generate_for_brand(brand, brands)

    print("\nDone. Suspicious (impersonation) samples created under dataset/suspicious/")


if __name__ == "__main__":
    main()