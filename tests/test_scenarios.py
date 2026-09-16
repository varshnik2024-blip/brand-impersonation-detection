"""
tests/test_scenarios.py
-------------------------
END-TO-END scenario tests through the full feature_pipeline mechanism:
genuine site, ASCII typosquat, IDN homograph attack, fake login page
(credential exfiltration), and a cloned/impersonated site (visual asset
reused for a different brand).

These exercise compute_full_feature_vector() -- the same function used by
both build_features.py (training) and detector.py (live inference) -- with
synthetic embeddings standing in for CLIP, so this suite runs anywhere with
no browser, no CLIP weights, and no network.

If a trained classifier exists at models/detector_model.pkl, each scenario
ALSO asserts on the actual verdict it produces, giving a true end-to-end
check. If no model has been trained yet, that half of each test is skipped
automatically -- the feature-level assertions (which are the important,
CI-safe part) still run.

Run with:  python -m unittest tests.test_scenarios -v
"""

import os
import sys
import unittest

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, os.path.join(PROJECT_ROOT, "code"))

from feature_pipeline import compute_full_feature_vector, FEATURE_COLUMNS

MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "detector_model.pkl")


def load_classifier_if_available():
    if not os.path.exists(MODEL_PATH):
        return None
    import joblib
    return joblib.load(MODEL_PATH)


def predict_verdict(classifier, features):
    import pandas as pd
    row = pd.DataFrame([[features[c] for c in FEATURE_COLUMNS]], columns=FEATURE_COLUMNS)
    genuine_probability = classifier.predict_proba(row)[0][1]
    return "GENUINE" if genuine_probability >= 0.5 else "IMPERSONATION", genuine_probability


class ScenarioTestCase(unittest.TestCase):
    """Shared fixture: a small 2-brand universe with fixed embeddings."""

    @classmethod
    def setUpClass(cls):
        rng = np.random.RandomState(42)
        cls.amazon_embedding = rng.rand(512)
        cls.paypal_embedding = rng.rand(512)
        cls.official_brands = {
            "amazon": {
                "domain": "amazon.in",
                "title": "Amazon.in: Online Shopping",
                "favicon_path": None,
                "embedding": cls.amazon_embedding,
            },
            "paypal": {
                "domain": "paypal.com",
                "title": "PayPal - Send Money",
                "favicon_path": None,
                "embedding": cls.paypal_embedding,
            },
        }
        cls.classifier = load_classifier_if_available()

    def run_scenario(self, target, embedding):
        features, matched_brand, consistency = compute_full_feature_vector(
            target, self.official_brands, target_embedding=embedding
        )
        verdict, genuine_probability = (None, None)
        if self.classifier is not None:
            verdict, genuine_probability = predict_verdict(self.classifier, features)
        return features, matched_brand, consistency, verdict, genuine_probability


class TestGenuineSite(ScenarioTestCase):
    """Scenario 1: a genuine site compared against itself."""

    def test_genuine_amazon(self):
        target = {
            "screenshot_path": None,
            "favicon_path": None,
            "title": "Amazon.in: Online Shopping",
            "domain": "amazon.in",
            "visible_text": "Amazon Great Indian Sale, shop electronics and more",
            "form_actions": ["https://amazon.in/cart/checkout"],
        }
        features, matched_brand, consistency, verdict, prob = self.run_scenario(
            target, self.amazon_embedding
        )

        self.assertEqual(matched_brand, "amazon")
        self.assertFalse(consistency["abstain"])
        self.assertEqual(features["is_idn"], 0)
        self.assertEqual(features["idn_gap"], 0.0)
        self.assertGreaterEqual(features["identity_consistency_score"], 0.9)
        if verdict is not None:
            self.assertEqual(verdict, "GENUINE")


class TestAsciiTyposquat(ScenarioTestCase):
    """Scenario 2: an ordinary ASCII typosquat domain, visually cloned."""

    def test_typosquat_domain(self):
        target = {
            "screenshot_path": None,
            "favicon_path": None,
            "title": "Amazon - Verify Your Account",
            "domain": "amaz0n-login.xyz",
            "visible_text": "Sign in to your Amazon account to continue",
            "form_actions": ["https://amaz0n-login.xyz/login/submit"],
        }
        features, matched_brand, consistency, verdict, prob = self.run_scenario(
            target, self.amazon_embedding  # visually identical to real amazon
        )

        self.assertEqual(matched_brand, "amazon")
        self.assertEqual(features["is_idn"], 0)  # NOT an IDN attack -- plain ASCII
        self.assertLess(features["domain_sim"], 1.0)  # raw domain clearly doesn't match
        if verdict is not None:
            self.assertEqual(verdict, "IMPERSONATION")


class TestIdnHomographAttack(ScenarioTestCase):
    """Scenario 3: a genuine Unicode homograph domain, visually cloned."""

    def test_homograph_domain(self):
        import idna
        homograph_domain = idna.encode("аmazon.in").decode()  # Cyrillic 'а'

        target = {
            "screenshot_path": None,
            "favicon_path": None,
            "title": "Amazon.in: Online Shopping",
            "domain": homograph_domain,
            "visible_text": "Amazon Great Indian Sale sign in to continue",
            "form_actions": [f"https://{homograph_domain}/login/submit"],
        }
        features, matched_brand, consistency, verdict, prob = self.run_scenario(
            target, self.amazon_embedding
        )

        self.assertEqual(matched_brand, "amazon")
        # This is the core homograph-detection claim: is_idn is set AND
        # there's a meaningful gap between "looks like the brand" (skeleton)
        # and "literally is the brand's domain" (raw) -- exactly the
        # signal a plain Levenshtein-only system cannot represent.
        self.assertEqual(features["is_idn"], 1)
        self.assertGreater(features["idn_gap"], 0.3)
        self.assertGreaterEqual(features["domain_skeleton_sim"], 0.95)
        if verdict is not None:
            self.assertEqual(verdict, "IMPERSONATION")


class TestFakeLoginPageFormExfiltration(ScenarioTestCase):
    """Scenario 4: a visually/textually convincing page whose login form
    submits credentials to an unrelated attacker-controlled domain."""

    def test_form_exfiltration(self):
        target = {
            "screenshot_path": None,
            "favicon_path": None,
            "title": "Amazon.in: Online Shopping",
            "domain": "amazon-secure-verify.top",
            "visible_text": "Amazon account security check, sign in to verify",
            "form_actions": ["https://data-collect-xyz.ru/save"],
        }
        features, matched_brand, consistency, verdict, prob = self.run_scenario(
            target, self.amazon_embedding
        )

        self.assertEqual(matched_brand, "amazon")
        self.assertEqual(features["has_form"], 1)
        # The form does NOT confirm the claimed brand -- this is the
        # specific tell that catches a stolen-HTML credential harvester
        # even when visual/text signals look convincing.
        self.assertLess(features["form_brand_sim"], 0.35)
        if verdict is not None:
            self.assertEqual(verdict, "IMPERSONATION")


class TestClonedAssetCrossBrandImpersonation(ScenarioTestCase):
    """Scenario 5: a page visually identical to Brand A, but its domain and
    text claim to be Brand B -- a generic phishing-kit-template reuse."""

    def test_cross_brand_asset_reuse(self):
        target = {
            "screenshot_path": None,
            "favicon_path": None,
            "title": "PayPal - Verify Your Account",  # claims to be PayPal...
            "domain": "paypal.xyz",                     # ...domain also claims PayPal...
            "visible_text": "Sign in to your PayPal account to continue",
            "form_actions": ["https://paypal.xyz/login"],
        }
        # ...but the VISUAL asset is Amazon's, not PayPal's -- a generic
        # phishing kit reusing whatever template it had on hand.
        features, matched_brand, consistency, verdict, prob = self.run_scenario(
            target, self.amazon_embedding
        )

        # Domain + text channels confidently say "paypal"; only the visual
        # channel disagrees (it matches Amazon's real embedding) -- exactly
        # the pattern the consistency mechanism is designed to surface.
        self.assertEqual(matched_brand, "paypal")
        self.assertLess(features["identity_consistency_score"], 1.0)
        visual_vote_brand = consistency["channel_votes"]["visual"][0]
        self.assertNotEqual(visual_vote_brand, "paypal")
        if verdict is not None:
            self.assertEqual(verdict, "IMPERSONATION")


if __name__ == "__main__":
    unittest.main()