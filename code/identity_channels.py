"""
identity_channels.py
---------------------
Generates FOUR INDEPENDENT brand-identity hypotheses for a target page, each
derived from a completely different modality. This is the foundation of the
Cross-Signal Identity Consistency mechanism (see consistency.py).

WHY INDEPENDENT CHANNELS, NOT ONE DECISION
The original system decided "which brand is this?" using ONLY the CLIP
screenshot similarity (see detector.py::find_closest_brand in the original
code). Every other signal (favicon/title/domain) was then computed only
against that single guess. If the visual guess was wrong, every downstream
score was computed against the wrong reference and became meaningless.

Here, instead, four SEPARATE, INDEPENDENT estimators each answer the same
question -- "which official brand does this evidence point to, and how
confident am I?" -- using non-overlapping evidence:

  Channel 1 (visual)     : CLIP screenshot embedding similarity
  Channel 2 (lexical)     : IDN/homograph-canonicalized domain similarity
  Channel 3 (textual)     : brand-name mentions in page title + visible text
  Channel 4 (structural)  : where on-page <form> elements submit data to

Each channel returns a score in [0, 1] for EVERY known brand, not just a
single winner -- this full distribution is what consistency.py needs to
measure agreement/disagreement between channels.

A genuine site's evidence is self-consistent by construction (it IS the
brand, so every channel naturally points to it). An impersonation attempt
only has to fool the channels it was designed to fool -- a typosquat fools
Channel 2 alone; a pixel-perfect visual clone with a mismatched form target
fools Channels 1 and 3 but not Channel 4. Consistency across independently-
sourced channels is therefore itself evidence, which is what the fusion
mechanism in consistency.py exploits.
"""

import re

from domain_canonicalize import canonicalize_domain
from feature_utils import clip_similarity, title_similarity

# A confident per-channel vote requires at least this score for the winning
# brand. Below this, the channel is treated as "no opinion" (abstains from
# voting) rather than contributing a noisy guess -- this matters a lot when
# a page's evidence is simply absent (e.g. no <form> on the page at all, no
# visible favicon), since silence is not the same as disagreement.
CHANNEL_ABSTAIN_THRESHOLD = 0.35


# ---------------------------------------------------------------------------
# Channel 1: Visual (CLIP screenshot embedding)
# ---------------------------------------------------------------------------
def visual_channel_scores(target_embedding, official_brands):
    """
    Returns {brand: similarity} for every official brand, using CLIP cosine
    similarity between the target screenshot and each brand's reference
    screenshot embedding.
    """
    scores = {}
    for brand, data in official_brands.items():
        if data.get("embedding") is None:
            continue
        scores[brand] = clip_similarity(target_embedding, data["embedding"])
    return scores


# ---------------------------------------------------------------------------
# Channel 2: Lexical / domain (IDN-canonicalized)
# ---------------------------------------------------------------------------
def _levenshtein_similarity(a, b):
    """Local helper: normalized Levenshtein similarity, 0..1."""
    import Levenshtein
    a, b = (a or "").lower(), (b or "").lower()
    if not a or not b:
        return 0.0
    dist = Levenshtein.distance(a, b)
    return round(max(0.0, 1.0 - dist / max(len(a), len(b))), 4)


def domain_channel_scores(target_domain, official_brands):
    """
    Returns {brand: similarity} using the SKELETON form of the target domain
    (see domain_canonicalize.py) compared against each brand's real domain.
    Using the skeleton means a homograph domain that RENDERS like a brand's
    domain scores highly here, even though its raw punycode string does not
    -- which is exactly the case the original Levenshtein-on-raw-string
    signal missed.
    """
    target_canon = canonicalize_domain(target_domain)
    target_skeleton = target_canon["skeleton_form"]

    scores = {}
    for brand, data in official_brands.items():
        brand_canon = canonicalize_domain(data["domain"])
        scores[brand] = _levenshtein_similarity(target_skeleton, brand_canon["skeleton_form"])
    return scores, target_canon


# ---------------------------------------------------------------------------
# Channel 3: Textual (brand-name mentions in title / visible text)
# ---------------------------------------------------------------------------
def _normalize_text(text):
    return re.sub(r"[^a-z0-9\s]", " ", (text or "").lower())


def text_channel_scores(target_title, target_visible_text, official_brands):
    """
    IMPORTANT DESIGN NOTE (found via real-data testing, not theoretical):
    Real pages routinely mention OTHER brands in their visible body text
    without that making the page ABOUT that brand -- e.g. Instagram's
    footer mentions "Meta"/"Facebook" (its parent company), YouTube's
    footer mentions "Google", a "Sign in with Google" button appears on
    countless unrelated sites, etc. Treating any exact word match ANYWHERE
    on the page as full-confidence (1.0) evidence caused a genuine bug:
    when a page's body text happened to mention a second brand by name, that
    second brand tied at 1.0 with the true brand, and Python's max() on a
    tied dict silently picked whichever brand came first alphabetically --
    corrupting the channel's vote on ~5 of 19 real genuine brands during
    testing (Instagram, YouTube, Apple, Netflix, OpenAI).

    The fix: a brand name appearing in the TITLE is strong, near-unambiguous
    evidence (a page's <title> essentially never legitimately names two
    different brands), so that earns full confidence. A mention ONLY in the
    body text is real but weaker evidence (that's exactly the case that was
    causing false ties), so it earns a capped, moderate score instead of
    competing on equal footing with a genuine title match.
    """
    title_words = set(_normalize_text(target_title).split())
    body_words = set(_normalize_text(target_visible_text).split())

    BODY_MENTION_SCORE = 0.6  # deliberately below CHANNEL_ABSTAIN_THRESHOLD's
                               # complement so a lone body mention can still
                               # vote, but never wins a tie against a real
                               # title match from another brand.

    scores = {}
    for brand, data in official_brands.items():
        brand_name = brand.lower()
        if brand_name in title_words:
            scores[brand] = 1.0
        elif brand_name in body_words:
            scores[brand] = BODY_MENTION_SCORE
        else:
            scores[brand] = title_similarity(target_title, data.get("title", ""))
    return scores

# ---------------------------------------------------------------------------
# Channel 4: Structural (form action destinations)
# ---------------------------------------------------------------------------
def form_channel_scores(form_action_domains, official_brands):
    """
    Returns {brand: score} based on where the page's <form> elements submit
    data to, using the same IDN-canonicalized skeleton comparison as
    Channel 2. This catches a distinct attack pattern: a page that visually
    AND lexically resembles a brand (fools Channels 1-3) but whose login
    form actually submits credentials to an unrelated attacker-controlled
    domain.

    `form_action_domains` is a list of raw domain/URL strings extracted from
    every <form action="..."> on the page. Returns an EMPTY dict (not
    zeros) if no forms were found -- this channel then correctly abstains
    from voting rather than asserting "no brand," which would otherwise
    look like strong evidence AGAINST every brand.
    """
    if not form_action_domains:
        return {}

    best_scores = {brand: 0.0 for brand in official_brands}
    for action_domain in form_action_domains:
        action_canon = canonicalize_domain(action_domain)
        for brand, data in official_brands.items():
            brand_canon = canonicalize_domain(data["domain"])
            sim = _levenshtein_similarity(action_canon["skeleton_form"], brand_canon["skeleton_form"])
            best_scores[brand] = max(best_scores[brand], sim)
    return best_scores


if __name__ == "__main__":
    fake_official_brands = {
        "amazon": {"domain": "amazon.in", "title": "Amazon.in: Online Shopping"},
        "paypal": {"domain": "paypal.com", "title": "PayPal - Send Money"},
    }

    print("-- domain_channel_scores (homograph attack on Amazon) --")
    scores, canon = domain_channel_scores("xn--mazon-3ve.in", fake_official_brands)
    print(scores, canon)

    print("\n-- text_channel_scores (page claims PayPal in text) --")
    print(text_channel_scores("Welcome to PayPal - Confirm your account", "", fake_official_brands))

    print("\n-- form_channel_scores (form posts to an unrelated attacker domain) --")
    print(form_channel_scores(["https://collect-data-now.ru/submit"], fake_official_brands))

    print("\n-- form_channel_scores (no forms on page) --")
    print(form_channel_scores([], fake_official_brands))