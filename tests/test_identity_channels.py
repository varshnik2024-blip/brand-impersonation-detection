"""
tests/test_identity_channels.py
---------------------------------
Unit tests for code/identity_channels.py -- the 4 independent brand-identity
channels. No CLIP/browser needed: the visual channel is tested with plain
numpy vectors standing in for CLIP embeddings, which is all it needs.

Run with:  python -m unittest tests.test_identity_channels -v
"""

import os
import sys
import unittest

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, os.path.join(PROJECT_ROOT, "code"))

from identity_channels import (
    visual_channel_scores,
    domain_channel_scores,
    text_channel_scores,
    form_channel_scores,
)


def make_official_brands():
    """A tiny 2-brand fixture used across most tests in this file."""
    rng = np.random.RandomState(0)
    return {
        "amazon": {
            "domain": "amazon.in",
            "title": "Amazon.in: Online Shopping",
            "embedding": rng.rand(512),
        },
        "paypal": {
            "domain": "paypal.com",
            "title": "PayPal - Send Money",
            "embedding": rng.rand(512),
        },
    }


class TestVisualChannel(unittest.TestCase):
    def test_identical_embedding_scores_near_one(self):
        brands = make_official_brands()
        scores = visual_channel_scores(brands["amazon"]["embedding"], brands)
        self.assertAlmostEqual(scores["amazon"], 1.0, places=4)

    def test_unrelated_embedding_scores_lower(self):
        brands = make_official_brands()
        scores = visual_channel_scores(brands["amazon"]["embedding"], brands)
        self.assertLess(scores["paypal"], scores["amazon"])

    def test_brand_missing_embedding_is_skipped(self):
        brands = make_official_brands()
        brands["paypal"]["embedding"] = None
        scores = visual_channel_scores(brands["amazon"]["embedding"], brands)
        self.assertNotIn("paypal", scores)


class TestDomainChannel(unittest.TestCase):
    def test_exact_domain_match_scores_one(self):
        brands = make_official_brands()
        scores, canon = domain_channel_scores("amazon.in", brands)
        self.assertEqual(scores["amazon"], 1.0)
        self.assertFalse(canon["is_idn"])

    def test_ascii_typosquat_scores_high_but_not_one(self):
        brands = make_official_brands()
        scores, _ = domain_channel_scores("amaz0n-login.xyz", brands)
        self.assertGreaterEqual(scores["amazon"], 0.5)
        self.assertLess(scores["amazon"], 1.0)

    def test_homograph_domain_scores_full_match_via_skeleton(self):
        import idna
        brands = make_official_brands()
        homograph = idna.encode("аmazon.in").decode()
        scores, canon = domain_channel_scores(homograph, brands)
        self.assertEqual(scores["amazon"], 1.0)  # this is the mechanism's whole point
        self.assertTrue(canon["is_idn"])


class TestTextChannel(unittest.TestCase):
    def test_brand_name_in_title_scores_full_confidence(self):
        brands = make_official_brands()
        scores = text_channel_scores("Welcome to PayPal - Confirm your account", "", brands)
        self.assertEqual(scores["paypal"], 1.0)

    def test_brand_name_only_in_body_scores_partial_confidence(self):
        # Regression test for the real bug found via testing: a body-only
        # mention must NOT tie with a genuine title match (see
        # identity_channels.py's text_channel_scores docstring).
        brands = make_official_brands()
        scores = text_channel_scores(
            "Instagram", "Instagram Meta Facebook About Blog Jobs Help", brands
        )
        # Neither brand is "instagram" in this fixture, but "paypal" mentioned
        # only in body text should score BELOW a hypothetical title match.
        scores2 = text_channel_scores("PayPal Official Site", "some unrelated footer text", brands)
        scores3 = text_channel_scores("Random Title", "footer mentions PayPal here", brands)
        self.assertEqual(scores2["paypal"], 1.0)       # title match -> full confidence
        self.assertLess(scores3["paypal"], 1.0)          # body-only match -> partial confidence
        self.assertGreater(scores3["paypal"], 0.0)        # but still some signal, not zero

    def test_no_mention_falls_back_to_title_similarity(self):
        brands = make_official_brands()
        scores = text_channel_scores("Completely Unrelated Page", "nothing relevant here", brands)
        self.assertLess(scores["amazon"], 0.5)
        self.assertLess(scores["paypal"], 0.5)


class TestFormChannel(unittest.TestCase):
    def test_no_forms_returns_empty_dict_not_zeros(self):
        brands = make_official_brands()
        scores = form_channel_scores([], brands)
        self.assertEqual(scores, {})

    def test_form_matching_brand_domain_scores_high(self):
        brands = make_official_brands()
        scores = form_channel_scores(["https://amazon.in/cart/checkout"], brands)
        self.assertEqual(scores["amazon"], 1.0)

    def test_form_pointing_elsewhere_scores_low_for_both_brands(self):
        brands = make_official_brands()
        scores = form_channel_scores(["https://data-collect-xyz.ru/save"], brands)
        self.assertLess(scores["amazon"], 0.35)
        self.assertLess(scores["paypal"], 0.35)


if __name__ == "__main__":
    unittest.main()