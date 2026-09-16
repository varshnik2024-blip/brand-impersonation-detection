"""
consistency.py
---------------
THE CORE MECHANISM: fuses the four independent per-channel brand-identity
hypotheses (from identity_channels.py) into:

  1. A single "matched brand" decision (replacing the old CLIP-only pick)
  2. An Identity Consistency Score -- a new, trained ML feature quantifying
     how much the independent channels agree with each other
  3. An abstention decision -- if no channel is confident about ANYTHING,
     the system reports "insufficient confidence" instead of forcing a
     genuine/impersonation verdict

WHY THIS IS THE NOVEL PART (not just "using more signals")
Feeding 4 raw similarity scores into a classifier (which is what the
original system already did) lets the model learn correlations between
each signal and the label, but it never explicitly represents WHETHER THE
SIGNALS AGREE WITH EACH OTHER ABOUT WHO THE PAGE CLAIMS TO BE. Two very
different situations can produce a similar 4-feature vector under the old
scheme:

  (a) A weak-but-uniform impersonation (everything scores medium-low)
  (b) A strong partial impersonation (visual + text confidently say "Amazon",
      but the form action confidently disagrees and points elsewhere)

(b) is arguably the more dangerous case (it convincingly LOOKS right on the
signals a human would notice) and is exactly what a credential-harvesting
kit built from stolen real HTML/CSS produces. The consistency score is
engineered specifically to surface (b) as a first-class, explicit signal,
rather than relying on a classifier to implicitly rediscover the pattern
from a small dataset.
"""

from collections import Counter

CHANNEL_ABSTAIN_THRESHOLD = 0.35   # a channel below this score has "no opinion"
MIN_CONFIDENT_CHANNELS = 2         # need at least this many opinions to trust majority vote
ABSTENTION_CONFIDENCE_FLOOR = 0.45  # overall system abstains if no channel clears this


def _channel_vote(score_dict, threshold=CHANNEL_ABSTAIN_THRESHOLD):
    """
    Reduces a channel's full {brand: score} distribution to a single vote:
    (best_brand, best_score) if best_score clears the confidence threshold,
    otherwise (None, best_score) meaning "this channel has no opinion."
    """
    if not score_dict:
        return None, 0.0
    best_brand = max(score_dict, key=score_dict.get)
    best_score = score_dict[best_brand]
    if best_score < threshold:
        return None, best_score
    return best_brand, best_score


def compute_identity_consistency(channel_scores):
    """
    channel_scores: dict mapping channel name -> {brand: score} distribution,
    e.g. {"visual": {...}, "domain": {...}, "text": {...}, "form": {...}}
    (form's dict may be empty if the page had no <form> elements at all.)

    Returns a dict:
      {
        "matched_brand":          str or None,
        "consistency_score":      float 0..1,
        "max_channel_confidence": float 0..1,
        "channel_votes":          {channel: (brand_or_None, score)},
        "num_confident_channels": int,
        "abstain":                bool,
      }
    """
    votes = {name: _channel_vote(scores) for name, scores in channel_scores.items()}
    confident_votes = {name: (brand, score) for name, (brand, score) in votes.items() if brand is not None}

    max_channel_confidence = max(
        (score for _, (_, score) in votes.items()), default=0.0
    )

    if not confident_votes:
        # No channel had any real opinion at all -- cannot respond responsibly.
        return {
            "matched_brand": None,
            "consistency_score": 0.0,
            "max_channel_confidence": max_channel_confidence,
            "channel_votes": votes,
            "num_confident_channels": 0,
            "abstain": True,
        }

    # Majority vote among confident channels, weighted by each channel's own
    # confidence (so a channel that is barely over the threshold counts for
    # less than one that is near-certain).
    brand_weight = Counter()
    for brand, score in confident_votes.values():
        brand_weight[brand] += score
    matched_brand = brand_weight.most_common(1)[0][0]

    # Consistency = fraction of confident channels that AGREE with the
    # majority brand, weighted by their confidence. 1.0 = every confident
    # channel agrees; low values = channels are actively pointing at
    # different brands (the "signals disagree" case this mechanism targets).
    agreeing_weight = sum(score for brand, score in confident_votes.values() if brand == matched_brand)
    total_weight = sum(score for _, score in confident_votes.values())
    consistency_score = round(agreeing_weight / total_weight, 4) if total_weight > 0 else 0.0

    abstain = max_channel_confidence < ABSTENTION_CONFIDENCE_FLOOR

    return {
        "matched_brand": matched_brand,
        "consistency_score": consistency_score,
        "max_channel_confidence": round(max_channel_confidence, 4),
        "channel_votes": votes,
        "num_confident_channels": len(confident_votes),
        "abstain": abstain,
    }


if __name__ == "__main__":
    print("-- Case A: all channels agree on 'amazon' (genuine-looking) --")
    result = compute_identity_consistency({
        "visual": {"amazon": 0.95, "paypal": 0.10},
        "domain": {"amazon": 0.98, "paypal": 0.05},
        "text":   {"amazon": 1.00, "paypal": 0.02},
        "form":   {"amazon": 0.90, "paypal": 0.05},
    })
    print(result)

    print("\n-- Case B: visual+text say 'amazon', form silently disagrees (credential exfil pattern) --")
    result = compute_identity_consistency({
        "visual": {"amazon": 0.92, "paypal": 0.08},
        "domain": {"amazon": 0.85, "paypal": 0.10},
        "text":   {"amazon": 1.00, "paypal": 0.00},
        "form":   {"amazon": 0.15, "paypal": 0.65},  # form posts to something paypal-ish instead
    })
    print(result)

    print("\n-- Case C: nothing confident at all -> abstain --")
    result = compute_identity_consistency({
        "visual": {"amazon": 0.20, "paypal": 0.18},
        "domain": {"amazon": 0.10, "paypal": 0.12},
        "text":   {},
        "form":   {},
    })
    print(result)