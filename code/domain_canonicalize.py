"""
domain_canonicalize.py
-----------------------
IDN / punycode / Unicode-confusable-aware domain canonicalization.

WHY THIS EXISTS
The original system's `domain_similarity()` ran plain Levenshtein distance on
the raw domain string. That works for ASCII typosquats ("goog1e-login.xyz")
but is blind to IDN homograph attacks, where an attacker registers a domain
using look-alike Unicode characters from other scripts (Cyrillic, Greek,
etc.) that a browser renders as if they were the real domain. Under naive
Levenshtein, a homograph domain and its punycode form look like a completely
different, unrelated string -- not "close to" the real brand -- so the old
signal misses this attack class entirely.

WHAT THIS MODULE DOES
Given any domain (already in punycode / xn-- form, or already Unicode, or
plain ASCII), this module produces THREE normalized representations:

  1. unicode_form  - what a browser address bar would actually display
                      (punycode decoded back to Unicode, if applicable)
  2. ascii_form     - the raw ASCII/punycode wire form
  3. skeleton_form  - unicode_form with every visually-confusable character
                      replaced by its plain-Latin look-alike, then Unicode
                      NFKD-normalized and stripped of combining marks

The skeleton_form is the key output: two domains that render identically (or
near-identically) to a human eye collapse to the same or a very similar
skeleton, REGARDLESS of which Unicode script was actually used to register
them. This lets downstream similarity scoring (Levenshtein, brand matching)
operate on "what a human would actually perceive," rather than raw code
points.

This is used as a preprocessing step by identity_channels.py for both the
domain channel and the form-action channel, since both need to compare
attacker-controlled domain strings against known-brand domains fairly.
"""

import unicodedata
from urllib.parse import urlparse

import idna

# ---------------------------------------------------------------------------
# Confusable-character table
# ---------------------------------------------------------------------------
# A practical (not exhaustive) mapping of visually-confusable Unicode
# characters to their plain-Latin equivalent, covering the character classes
# most commonly abused in real IDN homograph attacks: Cyrillic, Greek,
# fullwidth Latin, and a handful of Latin-extended look-alikes.
#
# This is intentionally a self-contained table (not an external dependency)
# so the canonicalization mechanism is fully auditable and does not rely on
# a third-party confusables package that may change behavior between
# versions.
CONFUSABLES = {
    # Cyrillic -> Latin
    "а": "a", "А": "a", "е": "e", "Е": "e", "о": "o", "О": "o",
    "р": "p", "Р": "p", "с": "c", "С": "c", "у": "y", "У": "y",
    "х": "x", "Х": "x", "і": "i", "І": "i", "ѕ": "s", "Ѕ": "s",
    "ј": "j", "Ј": "j", "к": "k", "К": "k", "м": "m", "М": "m",
    "н": "h", "Н": "h", "т": "t", "Т": "t", "в": "b", "В": "b",
    "г": "r", "Г": "r", "д": "d", "п": "n", "л": "l", "ц": "u",

    # Greek -> Latin
    "α": "a", "Α": "a", "β": "b", "Β": "b", "ο": "o", "Ο": "o",
    "ρ": "p", "Ρ": "p", "τ": "t", "Τ": "t", "υ": "u", "γ": "y",
    "ι": "i", "Ι": "i", "κ": "k", "Κ": "k", "ν": "v", "Ν": "n",
    "χ": "x", "Χ": "x", "η": "n", "μ": "u",

    # Fullwidth Latin -> ASCII (common in some spoof kits)
    "ａ": "a", "ｂ": "b", "ｃ": "c", "ｄ": "d", "ｅ": "e", "ｆ": "f",
    "ｇ": "g", "ｈ": "h", "ｉ": "i", "ｊ": "j", "ｋ": "k", "ｌ": "l",
    "ｍ": "m", "ｎ": "n", "ｏ": "o", "ｐ": "p", "ｑ": "q", "ｒ": "r",
    "ｓ": "s", "ｔ": "t", "ｕ": "u", "ｖ": "v", "ｗ": "w", "ｘ": "x",
    "ｙ": "y", "ｚ": "z",

    # Digit / punctuation look-alikes frequently mixed with Latin
    "0": "o", "1": "l", "3": "e", "4": "a", "5": "s", "7": "t",
    "@": "a",
}


def _strip_combining_marks(text):
    """Removes accents/diacritics after NFKD decomposition (e.g. 'ĺ' -> 'l')."""
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def punycode_to_unicode(label):
    """
    Decodes a single punycode label (e.g. 'xn--pple-43d') to its Unicode
    form (e.g. 'аpple'). Returns the input unchanged if it isn't valid
    punycode or isn't an xn-- label.
    """
    if not label.lower().startswith("xn--"):
        return label
    try:
        return idna.decode(label)
    except (idna.IDNAError, UnicodeError):
        return label


def _extract_host(url_or_domain):
    """Extracts just the hostname from a URL or raw domain string."""
    value = (url_or_domain or "").strip()
    if "://" in value:
        host = urlparse(value).netloc
    else:
        host = value
    # Strip any accidental path/port/credentials
    host = host.split("/")[0].split("@")[-1].split(":")[0]
    return host.lower().strip(".")


def to_unicode_form(host):
    """Decodes every punycode label in a hostname back to Unicode."""
    labels = host.split(".")
    return ".".join(punycode_to_unicode(label) for label in labels)


def to_skeleton(unicode_host):
    """
    Reduces a Unicode hostname to a plain-ASCII 'skeleton' representing what
    a human would visually perceive, by:
      1. Mapping every known confusable character to its Latin equivalent
      2. NFKD-normalizing and stripping combining marks/accents
      3. Lowercasing

    Two domains that a human would read as "the same word" collapse to the
    same (or a very close) skeleton, even if they were registered using
    entirely different Unicode scripts.
    """
    mapped = "".join(CONFUSABLES.get(ch, ch) for ch in unicode_host)
    stripped = _strip_combining_marks(mapped)
    return stripped.lower()


def canonicalize_domain(url_or_domain):
    """
    Main entry point. Given a URL or raw domain, returns a dict with every
    normalized representation needed by the identity channels:

      {
        "host_raw":      "xn--pple-43d.com"      (as received)
        "unicode_form":  "аpple.com"              (punycode decoded)
        "skeleton_form": "apple.com"              (confusables collapsed)
        "is_idn":        True                     (had any xn-- label)
        "has_confusable_chars": True               (skeleton != unicode form)
      }
    """
    host_raw = _extract_host(url_or_domain)
    unicode_form = to_unicode_form(host_raw)
    skeleton_form = to_skeleton(unicode_form)

    return {
        "host_raw": host_raw,
        "unicode_form": unicode_form,
        "skeleton_form": skeleton_form,
        "is_idn": any(label.lower().startswith("xn--") for label in host_raw.split(".")),
        "has_confusable_chars": skeleton_form != unicode_form.lower(),
    }


if __name__ == "__main__":
    # Self-test with a real-world-style homograph example (Cyrillic 'а' in
    # place of Latin 'a', punycode-encoded the way a real attacker's domain
    # would appear on the wire).
    examples = [
        "amazon.in",                       # genuine, plain ASCII
        "amaz0n-login.xyz",                # ASCII typosquat (old system already caught this)
        idna.encode("аmazon.in").decode(), # Cyrillic 'а' homograph, punycode-encoded
    ]
    for ex in examples:
        result = canonicalize_domain(ex)
        print(f"{ex!r:35s} -> {result}")