"""
tests/test_domain_canonicalize.py
----------------------------------
Unit tests for code/domain_canonicalize.py -- the IDN/homograph
canonicalization module. Runs with zero external dependencies (no browser,
no CLIP, no network) so it can run anywhere, including CI.

Run with:  python -m unittest tests.test_domain_canonicalize -v
       or: python -m unittest discover tests -v
"""

import os
import sys
import unittest

import idna

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, os.path.join(PROJECT_ROOT, "code"))

from domain_canonicalize import canonicalize_domain, to_skeleton, punycode_to_unicode


class TestDomainCanonicalize(unittest.TestCase):
    def test_plain_ascii_domain_is_unchanged(self):
        result = canonicalize_domain("amazon.in")
        self.assertEqual(result["host_raw"], "amazon.in")
        self.assertEqual(result["unicode_form"], "amazon.in")
        self.assertEqual(result["skeleton_form"], "amazon.in")
        self.assertFalse(result["is_idn"])
        self.assertFalse(result["has_confusable_chars"])

    def test_url_input_extracts_host_only(self):
        result = canonicalize_domain("https://amazon.in/some/path?query=1")
        self.assertEqual(result["host_raw"], "amazon.in")

    def test_ascii_typosquat_with_digit_confusables(self):
        # "amaz0n" uses a digit-lookalike -- not IDN-encoded, but the
        # skeleton should still collapse '0' -> 'o'.
        result = canonicalize_domain("amaz0n-login.xyz")
        self.assertFalse(result["is_idn"])
        self.assertTrue(result["has_confusable_chars"])
        self.assertEqual(result["skeleton_form"], "amazon-login.xyz")

    def test_real_cyrillic_homograph_collapses_to_real_domain_skeleton(self):
        # This is the core claim of the mechanism: a genuine Cyrillic
        # homograph of "amazon.in", encoded exactly as it would appear on
        # the wire (punycode), must decode and collapse to the SAME
        # skeleton as the real domain, while still being flagged as IDN.
        homograph_punycode = idna.encode("аmazon.in").decode()  # Cyrillic 'а'
        result = canonicalize_domain(homograph_punycode)

        real_domain_skeleton = canonicalize_domain("amazon.in")["skeleton_form"]

        self.assertTrue(result["is_idn"])
        self.assertTrue(result["has_confusable_chars"])
        self.assertEqual(result["skeleton_form"], real_domain_skeleton)
        # And critically: the RAW punycode string looks nothing like the
        # real domain -- this is exactly what the original system's plain
        # Levenshtein-on-raw-string signal would miss entirely.
        self.assertNotEqual(result["host_raw"], "amazon.in")

    def test_non_punycode_label_is_returned_unchanged(self):
        self.assertEqual(punycode_to_unicode("amazon"), "amazon")

    def test_invalid_punycode_label_degrades_gracefully(self):
        # Malformed "xn--" label should not crash -- falls back to the raw label.
        result = punycode_to_unicode("xn--not-valid-punycode-!!!")
        self.assertIsInstance(result, str)

    def test_greek_homograph_also_collapses(self):
        # Greek omicron/rho/omega look-alikes for a different brand name.
        homograph_punycode = idna.encode("gοοgle.com").decode()  # Greek omicron x2
        result = canonicalize_domain(homograph_punycode)
        self.assertTrue(result["is_idn"])
        self.assertEqual(result["skeleton_form"], "google.com")

    def test_skeleton_is_case_insensitive(self):
        self.assertEqual(to_skeleton("Amazon.In"), to_skeleton("amazon.in"))


if __name__ == "__main__":
    unittest.main()