from domain_canonicalize import canonicalize_domain
from feature_utils import favicon_similarity, title_similarity, domain_similarity
from identity_channels import (
    visual_channel_scores, domain_channel_scores, text_channel_scores, form_channel_scores,
)
from consistency import compute_identity_consistency

FEATURE_COLUMNS = [
    "screenshot_sim", "favicon_sim", "title_sim", "domain_sim",
    "domain_skeleton_sim", "is_idn", "idn_gap", "text_brand_sim",
    "has_form", "form_brand_sim", "identity_consistency_score", "max_channel_confidence",
]
ORIGINAL_FEATURE_COLUMNS = ["screenshot_sim", "favicon_sim", "title_sim", "domain_sim"]

# Columns used for a FAIR comparison against the true original system --
# see compute_original_style_features() below. These are computed against
# a brand chosen by CLIP-only matching, not the new consistency mechanism,
# so they actually exercise the original system's real behavior.
ORIGINAL_STYLE_FEATURE_COLUMNS = ["orig_screenshot_sim", "orig_favicon_sim", "orig_title_sim", "orig_domain_sim"]

def compute_full_feature_vector(target, official_brands, target_embedding=None):
    visible_text = target.get("visible_text", "")
    form_actions = target.get("form_actions") or []

    visual_scores = visual_channel_scores(target_embedding, official_brands) if target_embedding is not None else {}
    domain_scores, target_domain_canon = domain_channel_scores(target["domain"], official_brands)
    text_scores = text_channel_scores(target.get("title", ""), visible_text, official_brands)
    form_scores = form_channel_scores(form_actions, official_brands)

    consistency_result = compute_identity_consistency({
        "visual": visual_scores, "domain": domain_scores, "text": text_scores, "form": form_scores,
    })
    matched_brand = consistency_result["matched_brand"]

    if matched_brand is None:
        all_scores = {}
        for scores in (visual_scores, domain_scores, text_scores, form_scores):
            for brand, score in scores.items():
                all_scores[brand] = max(all_scores.get(brand, 0.0), score)
        matched_brand = max(all_scores, key=all_scores.get) if all_scores else next(iter(official_brands))

    reference = official_brands[matched_brand]
    screenshot_sim = visual_scores.get(matched_brand, 0.0)

    favicon_sim = 0.0
    if target.get("favicon_path") and reference.get("favicon_path"):
        favicon_sim = favicon_similarity(target["favicon_path"], reference["favicon_path"])

    title_sim = title_similarity(target.get("title", ""), reference.get("title", ""))
    domain_sim_raw = domain_similarity(target["domain"], reference["domain"])

    domain_skeleton_sim = domain_scores.get(matched_brand, 0.0)
    is_idn = 1 if target_domain_canon["is_idn"] else 0
    idn_gap = round(max(0.0, domain_skeleton_sim - domain_sim_raw), 4)

    text_brand_sim = text_scores.get(matched_brand, 0.0)
    has_form = 1 if form_actions else 0
    form_brand_sim = form_scores.get(matched_brand, 0.0) if form_scores else 0.0

    features = {
        "screenshot_sim": screenshot_sim, "favicon_sim": favicon_sim, "title_sim": title_sim,
        "domain_sim": domain_sim_raw, "domain_skeleton_sim": domain_skeleton_sim, "is_idn": is_idn,
        "idn_gap": idn_gap, "text_brand_sim": text_brand_sim, "has_form": has_form,
        "form_brand_sim": form_brand_sim,
        "identity_consistency_score": consistency_result["consistency_score"],
        "max_channel_confidence": consistency_result["max_channel_confidence"],
    }
    return features, matched_brand, consistency_result


def compute_original_style_features(target, official_brands, target_embedding=None):
    """
    Reproduces what the ORIGINAL system (before this improvement) would have
    computed: brand identity chosen by CLIP screenshot similarity ALONE
    (visual_channel_scores' argmax), then the same 4 raw signals compared
    against THAT brand -- exactly mirroring the original detector.py's
    find_closest_brand() logic.

    This exists ONLY for fair before/after comparison in evaluate_model.py.
    Without it, an "original vs improved" comparison would accidentally
    reuse features that were already computed using the NEW brand-discovery
    mechanism, silently hiding the very problem (a wrong single-signal
    brand match corrupting every downstream score) this project's core
    contribution is meant to fix.

    Returns (feature_dict, matched_brand_original)
    """
    visual_scores = visual_channel_scores(target_embedding, official_brands) if target_embedding is not None else {}

    if not visual_scores:
        matched_brand = next(iter(official_brands))
    else:
        matched_brand = max(visual_scores, key=visual_scores.get)

    reference = official_brands[matched_brand]

    screenshot_sim = visual_scores.get(matched_brand, 0.0)
    favicon_sim = 0.0
    if target.get("favicon_path") and reference.get("favicon_path"):
        favicon_sim = favicon_similarity(target["favicon_path"], reference["favicon_path"])
    title_sim = title_similarity(target.get("title", ""), reference.get("title", ""))
    domain_sim_raw = domain_similarity(target["domain"], reference["domain"])

    features = {
        "orig_screenshot_sim": screenshot_sim,
        "orig_favicon_sim": favicon_sim,
        "orig_title_sim": title_sim,
        "orig_domain_sim": domain_sim_raw,
    }
    return features, matched_brand