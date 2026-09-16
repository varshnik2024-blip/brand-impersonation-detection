import csv
import json
import os
import re
from urllib.parse import urljoin, urlparse

import requests
from playwright.sync_api import sync_playwright

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)  # code/ -> project root

BRANDS_CSV = os.path.join(PROJECT_ROOT, "brands.csv")
DATASET_DIR = os.path.join(PROJECT_ROOT, "dataset", "official")

# How much visible text to keep from the page body. This only needs to be
# enough for the text channel to see whether a brand name is mentioned near
# the top of the page -- it does not need the entire page.
VISIBLE_TEXT_MAX_CHARS = 2000

os.makedirs(DATASET_DIR, exist_ok=True)


def read_brands(csv_path):
    brands = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            brands.append({"brand": row["brand"].strip(), "domain": row["domain"].strip()})
    return brands


def find_favicon_url(page, base_url):
    """
    Tries to find the favicon URL from <link rel="icon"> tags.
    Falls back to /favicon.ico if nothing is found in the HTML.
    """
    icon_hrefs = page.eval_on_selector_all(
        "link[rel*='icon']",
        "elements => elements.map(el => el.getAttribute('href'))",
    )

    for href in icon_hrefs:
        if href:
            return urljoin(base_url, href)

    # Fallback: standard favicon.ico location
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
    """
    Resolves a raw <form action="..."> attribute to an absolute URL.

    Per the HTML spec, a form with NO action attribute (or an empty one)
    submits to the page's own current URL -- so an empty action is NOT "no
    destination," it's "submits to itself," which is exactly the behavior a
    genuine site has. This distinction matters: if we treated a missing
    action as "unknown," a genuine site's own login form (which very often
    omits the action attribute entirely) would look identical to a page
    with no form at all, weakening the structural channel exactly on
    genuine sites.
    """
    if not action_attr or not action_attr.strip():
        return base_url
    return urljoin(base_url, action_attr.strip())


def extract_form_actions(page, base_url):
    """
    Extracts every <form> element's resolved destination URL on the page.
    This is the raw evidence Channel 4 (structural/form-action) in
    identity_channels.py compares against each brand's known domain.
    Returns an empty list if the page has no forms at all -- callers must
    NOT treat that the same as "form points nowhere suspicious"; see the
    has_form flag handling in feature_pipeline.py.
    """
    try:
        raw_actions = page.eval_on_selector_all(
            "form",
            "forms => forms.map(f => f.getAttribute('action'))",
        )
    except Exception:
        return []
    return [resolve_form_action(action, base_url) for action in raw_actions]


def extract_visible_text(page, max_chars=VISIBLE_TEXT_MAX_CHARS):
    """
    Extracts the visible (rendered) body text of the page, truncated to
    max_chars. This is the raw evidence Channel 3 (textual/brand-mention)
    in identity_channels.py searches for brand-name occurrences in.
    Uses page.inner_text() rather than raw HTML so hidden/script content
    doesn't pollute the signal -- we want what a human visitor would
    actually read.
    """
    try:
        text = page.inner_text("body")
    except Exception:
        return ""
    collapsed = re.sub(r"\s+", " ", text).strip()
    return collapsed[:max_chars]


def collect_for_brand(playwright, brand, domain):
    brand_dir = os.path.join(DATASET_DIR, brand)
    os.makedirs(brand_dir, exist_ok=True)

    url = f"https://{domain}"
    print(f"[+] Collecting: {brand} -> {url}")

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
    # Hide the navigator.webdriver flag that sites use to detect automation
    page.add_init_script(
        "Object.defineProperty(navigator, 'webdriver', { get: () => undefined });"
    )

    title = ""
    favicon_url = ""
    favicon_saved = False
    visible_text = ""
    form_actions = []

    try:
        try:
            # Primary attempt: wait for the page to be fully idle (best quality screenshot)
            page.goto(url, timeout=20000, wait_until="networkidle")
        except Exception:
            # Fallback: some sites (e.g. Amazon) never go fully idle due to
            # background analytics/ads. Fall back to "load" + a fixed pause
            # instead of failing the whole collection.
            print("    [i] networkidle timed out, retrying with 'load' strategy...")
            page.goto(url, timeout=45000, wait_until="load")
            page.wait_for_timeout(4000)  # let late content/images settle

        # Some sites (notably Amazon) show a bot-check interstitial like
        # "Click the button below to continue shopping" instead of the real
        # homepage when they detect an automated browser. Detect and click
        # through it if present.
        try:
            continue_button = page.get_by_text("Continue shopping", exact=False)
            if continue_button.count() > 0:
                print("    [i] Bot-check interstitial detected, clicking through...")
                continue_button.first.click(timeout=5000)
                page.wait_for_load_state("load", timeout=15000)
                page.wait_for_timeout(3000)
        except Exception:
            pass  # No interstitial found, or click failed — proceed normally

        # Give the page a moment to fully settle before checking for popups —
        # some consent banners take a second or two to appear.
        page.wait_for_timeout(1500)

        # Some sites show a cookie-consent banner on first visit that blocks
        # the real page content (title/favicon may not be ready yet).
        # These banners are frequently rendered INSIDE AN IFRAME (common with
        # consent tools like OneTrust), so we check the main page AND every
        # iframe on it.
        try:
            consent_clicked = False
            frames_to_check = [page] + page.frames

            for frame in frames_to_check:
                try:
                    consent_button = frame.get_by_role(
                        "button",
                        name=re.compile(r"accept|agree|got it|allow all", re.IGNORECASE),
                    )
                    if consent_button.count() > 0 and consent_button.first.is_visible():
                        print("    [i] Cookie-consent banner detected, accepting it...")
                        consent_button.first.click(timeout=5000)
                        page.wait_for_timeout(2000)
                        consent_clicked = True
                        break
                except Exception:
                    continue  # this frame didn't have it, try the next one

            if not consent_clicked:
                # Fallback: some banners use plain <a> or <div> "buttons"
                # instead of real <button> elements.
                consent_text = page.get_by_text(
                    re.compile(r"accept all|accept cookies|i agree", re.IGNORECASE)
                )
                if consent_text.count() > 0 and consent_text.first.is_visible():
                    print("    [i] Cookie-consent banner detected (text match), accepting it...")
                    consent_text.first.click(timeout=5000)
                    page.wait_for_timeout(2000)
        except Exception:
            pass  # No consent banner found, or click failed — proceed normally

        # Some sites (notably Flipkart) show a login/signup popup overlay on
        # page load. Try pressing Escape first (closes most modals), then
        # fall back to clicking a visible close ("X") button if present.
        try:
            page.keyboard.press("Escape")
            page.wait_for_timeout(1000)

            close_button = page.locator(
                "button[aria-label='Close'], "
                "span[role='button']:has-text('✕'), "
                "img[alt='Close']"
            )
            if close_button.count() > 0 and close_button.first.is_visible():
                print("    [i] Popup detected, closing it...")
                close_button.first.click(timeout=3000)
                page.wait_for_timeout(1000)
        except Exception:
            pass  # No popup found, or close failed — proceed normally

        title = page.title()
        if not title:
            # Title sometimes isn't ready immediately after dismissing a
            # popup/consent banner — give the page a moment and retry once.
            page.wait_for_timeout(2000)
            title = page.title()
            if not title:
                print("    [!] Page title came back empty even after retry.")

        # Screenshot
        screenshot_path = os.path.join(brand_dir, "homepage.png")
        page.screenshot(path=screenshot_path, full_page=False)
        print(f"    Saved screenshot -> {screenshot_path}")

        # Favicon
        favicon_url = find_favicon_url(page, url)
        favicon_path = os.path.join(brand_dir, "favicon.png")
        favicon_saved = download_favicon(favicon_url, favicon_path)

        if not favicon_saved:
            # Fallback: the <link rel="icon"> URL sometimes points to a
            # broken/blocked/oddly-formatted resource. Try the plain
            # root-domain favicon.ico as a second attempt before giving up.
            parsed = urlparse(url)
            fallback_url = f"{parsed.scheme}://{parsed.netloc}/favicon.ico"
            if fallback_url != favicon_url:
                print(f"    [i] Retrying favicon with fallback URL: {fallback_url}")
                favicon_saved = download_favicon(fallback_url, favicon_path)

        if favicon_saved:
            print(f"    Saved favicon -> {favicon_path}")
        else:
            print("    [!] No favicon saved")

        # --- NEW: visible text + form actions (feed Channels 3 and 4) ---
        visible_text = extract_visible_text(page)
        print(f"    Captured visible text ({len(visible_text)} chars)")

        form_actions = extract_form_actions(page, url)
        if form_actions:
            print(f"    Captured {len(form_actions)} form action(s): {form_actions}")
        else:
            print("    No <form> elements found on page")

    except Exception as e:
        print(f"    [!] Error collecting {brand}: {e}")
    finally:
        browser.close()

    meta = {
        "brand": brand,
        "domain": domain,
        "url": url,
        "title": title,
        "favicon_url": favicon_url,
        "favicon_saved": favicon_saved,
        "visible_text": visible_text,
        "form_actions": form_actions,
    }
    meta_path = os.path.join(brand_dir, "meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"    Saved metadata -> {meta_path}")


def main():
    brands = read_brands(BRANDS_CSV)

    with sync_playwright() as playwright:
        for entry in brands:
            collect_for_brand(playwright, entry["brand"], entry["domain"])

    print("\nDone. Official dataset updated with screenshots, favicons, visible text, form actions, and metadata.")


if __name__ == "__main__":
    main()