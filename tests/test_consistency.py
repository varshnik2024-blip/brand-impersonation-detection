"""
tests/test_consistency.py
---------------------------
Unit tests for code/consistency.py -- the core cross-channel fusion and
abstention mechanism (the central novel contribution).

Run with:  python -m unittest tests.test_consistency -v
"""

import os
import sys
import unittest

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, os.path.join(PROJECT_ROOT, "code"))

from consistency import compute_identity_consistency


class TestConsistency(unittest.TestCase):
    def test_full_agreement_scores_consistency_one(self):
        result = compute_identity_consistency({
            "visual": {"amazon": 0.95, "paypal": 0.10},
            "domain": {"amazon": 0.98, "paypal": 0.05},
            "text": {"amazon": 1.00, "paypal": 0.02},
            "form": {"amazon": 0.90, "paypal": 0.05},
        })
        self.assertEqual(result["matched_brand"], "amazon")
        self.assertEqual(result["consistency_score"], 1.0)
        self.assertFalse(result["abstain"])
        self.assertEqual(result["num_confident_channels"], 4)

    def test_one_channel_disagreeing_reduces_consistency(self):
        # 3 channels say "amazon", 1 channel (form) confidently says "paypal"
        # instead -- the exact pattern a credential-exfiltration attack
        # produces (visual+text+domain look right, form destination doesn't).
        result = compute_identity_consistency({
            "visual": {"amazon": 0.92, "paypal": 0.08},
            "domain": {"amazon": 0.85, "paypal": 0.10},
            "text": {"amazon": 1.00, "paypal": 0.00},
            "form": {"amazon": 0.15, "paypal": 0.65},
        })
        self.assertEqual(result["matched_brand"], "amazon")  # majority still wins
        self.assertLess(result["consistency_score"], 1.0)     # but consistency drops
        self.assertGreater(result["consistency_score"], 0.5)  # majority still dominates here
        self.assertFalse(result["abstain"])

    def test_no_confident_channels_abstains(self):
        result = compute_identity_consistency({
            "visual": {"amazon": 0.20, "paypal": 0.18},
            "domain": {"amazon": 0.10, "paypal": 0.12},
            "text": {},
            "form": {},
        })
        self.assertIsNone(result["matched_brand"])
        self.assertTrue(result["abstain"])
        self.assertEqual(result["consistency_score"], 0.0)
        self.assertEqual(result["num_confident_channels"], 0)

    def test_silent_channel_does_not_count_as_disagreement(self):
        # A channel with NO evidence (empty dict, e.g. no <form> on the page)
        # should not be treated the same as a channel that actively
        # disagrees -- consistency among the channels that DID have
        # evidence should stay high.
        result = compute_identity_consistency({
            "visual": {"amazon": 0.95, "paypal": 0.05},
            "domain": {"amazon": 0.98, "paypal": 0.02},
            "text": {"amazon": 1.00, "paypal": 0.00},
            "form": {},  # no forms found on the page at all
        })
        self.assertEqual(result["matched_brand"], "amazon")
        self.assertEqual(result["consistency_score"], 1.0)
        self.assertEqual(result["num_confident_channels"], 3)

    def test_max_channel_confidence_reflects_best_single_channel_even_if_below_threshold(self):
        result = compute_identity_consistency({
            "visual": {"amazon": 0.20},
            "domain": {"amazon": 0.34},  # just under the abstain threshold
            "text": {},
            "form": {},
        })
        self.assertEqual(result["max_channel_confidence"], 0.34)
        self.assertTrue(result["abstain"])  # below ABSTENTION_CONFIDENCE_FLOOR (0.45)


if __name__ == "__main__":
    unittest.main()