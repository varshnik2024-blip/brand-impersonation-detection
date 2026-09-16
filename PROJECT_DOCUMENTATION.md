# AI-Based Brand Impersonation Detection
## Multi-Channel Identity Consistency Verification

**Team:** Varshni K (24MID0039) · Rowena Shalom S (24MID0036) · Thenmozhi V (24MID0023)

---

## 1. What This System Does

Given any website URL, the system determines whether that site is impersonating a known legitimate brand, and returns:

- A **verdict**: `GENUINE`, `IMPERSONATION`, or `INSUFFICIENT_CONFIDENCE`
- A **confidence score**
- The **brand identity** it believes the page is claiming to be
- A **per-channel breakdown** showing exactly which evidence supported or contradicted that conclusion

It is delivered as a FastAPI service with a browser-based frontend.

---

## 2. Original System — Architecture and Limitations

### 2.1 Original architecture

```
URL → Playwright capture (screenshot, favicon, title, domain)
    → Brand identified by CLIP screenshot similarity ALONE
    → 4 raw signals computed against that one matched brand:
         screenshot_sim (CLIP)  ·  favicon_sim (pHash)
         title_sim (Levenshtein) ·  domain_sim (Levenshtein)
    → Logistic Regression → Genuine / Impersonation
```

### 2.2 Limitations identified by code review

| # | Limitation | Consequence |
|---|---|---|
| 1 | Brand identity decided by a **single** signal (`find_closest_brand()` used only CLIP) | A wrong visual match corrupts every downstream feature — they are all computed against the wrong reference |
| 2 | `domain_similarity()` used plain Levenshtein on the raw domain string | **Zero IDN/punycode awareness.** A Cyrillic homograph decodes to a punycode string that looks nothing like the real domain, so this attack class was invisible |
| 3 | Training data was 100% synthetic, single attack type | Model never saw partial-signal attacks |
| 4 | No abstention path | System always produced a confident verdict, even on ambiguous evidence |
| 5 | No structural/network signal | No visibility into where a login form actually submits credentials |
| 6 | `requirements.txt` incomplete | Missing `playwright`, `torch`, CLIP, `numpy`, `requests` |

---

## 3. Prior Art Findings

Searched: published papers, GitHub, and issued patents.

| Technique | Prior art status |
|---|---|
| **IDN/homograph detection** | Well covered — issued patents (US11777987, US10200405), academic tools (ShamFinder), native browser checks. **Not novel alone.** |
| **DOM/structural page-clone fingerprinting** | Well covered — multiple issued patents (US12021894, US11671448, US11381598) |
| **Logo detection + domain cross-verification** | **Phishpedia** (USENIX Security 2021) and **PhishIntention** (2022) do "identify-then-verify": detect logo → recognize brand → check domain matches. This is the closest prior art. |
| **Threshold-based verdict suppression** | Phishpedia already does this |
| **Cross-modal disagreement as an explicit scored ML feature** | Found in other ML domains (medical imaging uncertainty, multimodal deception detection), but **no application found to brand-identity verification in phishing detection** |
| **Documented weakness of visual detectors** | A 2024 real-world evaluation against 451,000 domains showed visual-similarity models degrade sharply outside curated benchmarks; brand-identification failure rates reach ~51% on extended/unseen brand sets |

**Honest caveat:** This reflects what is publicly findable. It is not a legal opinion. A patent attorney with access to unpublished/pending applications would need to perform a formal novelty search and claim-charting before any filing.

---

## 4. The Implemented Contribution

### 4.1 Core mechanism

Instead of one signal deciding brand identity, **four independent estimators each answer the same question** using non-overlapping evidence:

| Channel | Evidence source | Module |
|---|---|---|
| **1. Visual** | CLIP screenshot embedding similarity | `identity_channels.visual_channel_scores` |
| **2. Lexical** | IDN/homograph-canonicalized domain similarity | `identity_channels.domain_channel_scores` |
| **3. Textual** | Brand-name mentions in title + visible body text | `identity_channels.text_channel_scores` |
| **4. Structural** | Destination domains of on-page `<form>` elements | `identity_channels.form_channel_scores` |

Each returns a score for **every** known brand, not a single winner. `consistency.py` then:

1. Reduces each channel to a confident vote (or "no opinion" below threshold)
2. Picks the matched brand by **confidence-weighted majority**
3. Computes an **Identity Consistency Score** — the confidence-weighted fraction of voting channels that agree
4. **Abstains** entirely if no channel clears the confidence floor

The consistency score becomes a trained ML feature alongside the raw similarity signals — expanding the feature vector from 4 to 12.

### 4.2 Why this is more than "using more signals"

Feeding more raw scores into a classifier does not represent **whether the signals agree about who the page claims to be**. Two very different situations produce similar raw vectors:

- **(a)** A weak uniform impersonation — everything scores medium-low
- **(b)** A strong *partial* impersonation — visual and text confidently say "Amazon," but the form destination confidently disagrees

Case (b) is the more dangerous one (it looks right on the signals a human notices) and is exactly what a credential-harvesting kit built from stolen HTML/CSS produces. The consistency score is engineered to surface (b) explicitly.

### 4.3 New architecture

```
URL
 │
 ▼  Playwright capture
 ├─ screenshot ─ favicon ─ title ─ domain ─ visible text ─ form actions
 │
 ▼  IDN/punycode canonicalization (domain_canonicalize.py)
 │      raw → unicode form → skeleton form (+ is_idn flag)
 │
 ▼  FOUR INDEPENDENT IDENTITY CHANNELS (identity_channels.py)
 │   visual │ lexical │ textual │ structural
 │      each scores EVERY known brand
 │
 ▼  CONSISTENCY FUSION (consistency.py)
 │   confidence-weighted vote → matched brand
 │   agreement measure → identity_consistency_score
 │   confidence floor → abstain decision
 │
 ▼  12-FEATURE VECTOR (feature_pipeline.py)
 │   4 original + domain_skeleton_sim, is_idn, idn_gap,
 │   text_brand_sim, has_form, form_brand_sim,
 │   identity_consistency_score, max_channel_confidence
 │
 ▼  Logistic Regression → verdict + confidence
 │
 ▼  FastAPI (app.py) → frontend (index.html)
```

---

## 5. Measured Results

**Evaluation protocol:** leave-one-brand-out (each brand held out entirely during training), 19 brands, 114 samples (19 genuine + 95 synthetic impersonations across 4 attack types).

### 5.1 Binary classification

| Metric | Original | Improved |
|---|---|---|
| Accuracy | 100% | 100% |
| Precision / Recall / F1 | 1.00 | 1.00 |
| False negatives (missed attacks) | 0 | 0 |
| False positives (genuine flagged) | 0 | 0 |

**Both saturate at 100%.** This metric does not distinguish the two systems on this dataset, because the synthetic fakes use obviously-templated titles and domains that simple per-signal cues already separate. Reporting only this number would be misleading.

### 5.2 Brand attribution accuracy — the metric that does distinguish them

A detector that says "impersonation" but names the **wrong brand** still fails its real job (alerting the right company, filing the right takedown).

| Attack type | n | Original | Improved |
|---|---|---|---|
| `typosquat_visual_clone` | 38 | 100% | 100% |
| `idn_homograph` | 19 | 100% | 100% |
| `form_exfiltration_mismatch` | 19 | 100% | 100% |
| **`cross_brand_asset_reuse`** | **19** | **0%** | **100%** |
| **Overall** | **95** | **80.0%** | **100.0%** |

The original CLIP-only brand match is wrong for **every single** cross-brand-asset-reuse sample — it follows the visual asset to the wrong brand. The multi-channel vote corrects all 19.

### 5.3 Live detection

Real end-to-end run against `https://amazon.in`:

```
Verdict: GENUINE (88.3% confidence)
Identity consistency: 100% agreement
  visual: amazon (0.955) │ domain: amazon (1.000)
  text:   amazon (1.000) │ form:   amazon (1.000)
Detection time: 30.0s   (dominated by Playwright page load)
```

### 5.4 Robustness observed in testing

An unresolvable IDN domain (page fails to load entirely) degrades gracefully: the visual, text, and form channels correctly report "no confident opinion," while the domain channel — which works on the URL string alone and needs no page load — still flags the homograph. Verdict: `IMPERSONATION` (98.5%), reached in 0.67s.

---

## 6. Bugs Found and Fixed Through Testing

Each was discovered by running against real data, not by inspection:

| Bug | Symptom | Fix |
|---|---|---|
| **Text-channel tie-break** | Instagram's footer mentions "Facebook"/"Meta"; both tied at 1.0, and `max()` broke the tie alphabetically — corrupting the channel vote for 5 of 19 genuine brands | Title mentions score 1.0; body-only mentions score 0.6 |
| **Stale embedding cache** | Apple's homepage scored 0.85 against *itself* (from a cached `.npy`) while Flipkart scored 0.86 — the system misidentified Apple as Flipkart | Compute reference embeddings fresh from current `homepage.png` |
| **Stale sample folders** | Old and new sample directories coexisted; dataset silently doubled to 209 rows | `shutil.rmtree()` before regeneration |
| **Unrealistic form injection** | Every synthetic fake had a form (95/95) while genuine sites were mixed (13/19) — classifier learned "has form → fake" (weight −2.64) and misclassified a perfect genuine self-comparison | Clones mirror their source's real form situation; only `form_exfiltration_mismatch` injects a suspicious form. Weight dropped to −0.62 |
| **Unfair comparison methodology** | "Original system" was being tested using features already computed via the *new* brand-discovery mechanism, hiding the exact flaw the project fixes | Added `compute_original_style_features()` reproducing CLIP-only matching |

---

## 7. Final Folder Structure

```
Brand-Impersonation-Detection/
├── brands.csv                          # 19 brand names + official domains
├── requirements.txt                    # MODIFIED — all deps + install notes
├── .gitignore                          # MODIFIED — venv, __pycache__, temp_capture
│
├── code/
│   ├── domain_canonicalize.py          # NEW — IDN/punycode/confusable canonicalization
│   ├── identity_channels.py            # NEW — the 4 independent identity channels
│   ├── consistency.py                  # NEW — fusion + abstention (core mechanism)
│   ├── feature_pipeline.py             # NEW — shared 12-feature assembly
│   ├── collect_dataset.py              # MODIFIED — + visible_text, form_actions
│   ├── generate_suspicious_samples.py  # MODIFIED — 4 attack types, realistic forms
│   ├── build_features.py               # MODIFIED — multi-channel + fair-comparison cols
│   ├── train_model.py                  # MODIFIED — 12 features
│   ├── evaluate_model.py               # MODIFIED — LOBO + attribution + abstention
│   ├── detector.py                     # MODIFIED — live pipeline + abstention
│   ├── app.py                          # MODIFIED — rich API response
│   ├── feature_utils.py                # unchanged
│   ├── generate_embeddings.py          # legacy (no longer used by the pipeline)
│   ├── analyze_features.py             # unchanged
│   ├── compare.py / download_logos.py / extract_features.py   # legacy
│   └── brands.csv
│
├── tests/                              # NEW
│   ├── test_domain_canonicalize.py     #  8 tests
│   ├── test_identity_channels.py       # 12 tests
│   ├── test_consistency.py             #  5 tests
│   └── test_scenarios.py               #  5 end-to-end scenarios
│
├── frontend/
│   └── index.html                      # MODIFIED — channel votes, consistency, IDN warning
│
├── dataset/
│   ├── official/<brand>/               # homepage.png, favicon.png, meta.json
│   ├── suspicious/<brand>_fake_N_<attack_type>/
│   └── features.csv                    # 114 rows × 12 features (+ comparison cols)
│
├── models/
│   └── detector_model.pkl              # trained Logistic Regression
│
└── embeddings/                         # legacy cached .npy (no longer read)
```

---

## 8. How to Run Everything

### 8.1 One-time setup

```bash
python -m venv venv
venv\Scripts\activate                  # Windows
# source venv/bin/activate             # macOS/Linux

pip install -r requirements.txt
pip install git+https://github.com/openai/CLIP.git
playwright install chromium
```

On a CPU-only machine, install the smaller PyTorch build instead of the default:
```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

### 8.2 Full pipeline (in order)

```bash
python code/collect_dataset.py              # ~3-5 min: visits 19 real brand sites
python code/generate_suspicious_samples.py  # ~30s: 95 synthetic fakes, 4 attack types
python code/build_features.py               # ~2 min: builds dataset/features.csv
python code/train_model.py                  # ~5s: trains + saves detector_model.pkl
python code/evaluate_model.py               # ~10s: LOBO + original-vs-improved comparison
```

### 8.3 Run the tests

```bash
python -m unittest discover tests -v        # expect: Ran 30 tests ... OK
```

### 8.4 Check a single URL from the command line

```bash
python code/detector.py https://amazon.in
```

### 8.5 Run the web app

```bash
uvicorn app:app --reload --app-dir code
```
Then open `frontend/index.html` in a browser. API docs at `http://127.0.0.1:8000/docs`.

---

## 9. Patent-Oriented Technical Description

> **Note:** This is drafting material describing the implemented mechanism in claim-like language. It is **not** a patent application and has not been reviewed by a patent professional. Novelty and patentability must be assessed by a qualified attorney.

### 9.1 Problem addressed

Existing visual brand-impersonation detectors determine which brand a page is impersonating from a **single** signal (whole-page visual similarity or logo match). When that signal is misled — by a generic template, a reused asset from a different brand, or an adversarially perturbed image — the brand identification fails, and every subsequent verification step is performed against the wrong reference. Existing systems have no mechanism to detect that their own identification was wrong.

### 9.2 Mechanism

A method for verifying the claimed brand identity of a web resource, comprising:

**(a) Multi-modal acquisition.** Retrieving, for a target web resource, at least: a rendered visual representation, a domain identifier, rendered visible text, and the submission-destination identifiers of interactive form elements.

**(b) Domain canonicalization.** Producing, for each domain identifier, a *skeleton representation* by decoding internationalized-domain encoding to its Unicode form, mapping visually-confusable characters across scripts to a common representative, and applying compatibility normalization — such that domains rendering identically to a human observer converge to the same skeleton regardless of the underlying character set; and deriving a *divergence measure* between similarity computed on the skeleton representation and similarity computed on the raw identifier.

**(c) Independent per-channel identification.** Generating, from each of a plurality of modalities independently, a confidence distribution over the full set of reference brand identities — such that no single modality determines the identification outcome.

**(d) Consistency fusion.** Reducing each distribution to a confident vote or a null vote based on a per-channel threshold; selecting a candidate identity by confidence-weighted aggregation across confident votes; and computing an **identity consistency measure** as the confidence-weighted proportion of confident votes concurring with the selected identity — wherein channels producing null votes are excluded from the measure rather than counted as dissent.

**(e) Confidence-gated abstention.** Withholding a classification verdict where no channel attains a minimum confidence, returning an indeterminate state instead of a forced classification.

**(f) Fused classification.** Providing the identity consistency measure, the domain divergence measure, the internationalized-encoding indicator, and per-channel similarity measures as input features to a trained classifier producing an impersonation likelihood.

### 9.3 Distinction from closest known prior art

Phishpedia/PhishIntention perform a **fixed two-signal check** (detect logo → recognize brand → verify domain matches that brand's allowlist), producing a binary match/mismatch outcome.

The mechanism here differs in that: identity hypotheses are generated **independently by N modalities** rather than by one detector verified against one attribute; agreement is expressed as a **continuous, confidence-weighted measure** rather than a binary check; that measure is supplied as a **trained classifier feature** rather than used as a hard rule; **null votes are distinguished from dissenting votes**, so absent evidence does not penalize a candidate identity; and abstention is **gated on the same fusion machinery** rather than on a separate detector threshold.

### 9.4 Demonstrated technical effect

On leave-one-brand-out evaluation across 19 brands, brand attribution accuracy improved from **80.0% to 100.0%**, with the entire gap in the attack class where the visual asset originates from a brand other than the one being claimed — the failure mode single-signal visual identification is structurally unable to detect. Binary classification accuracy was saturated at 100% for both systems on this dataset and therefore does not evidence the improvement.

### 9.5 Limitations to disclose

- Evaluation used **19 brands and synthetic impersonation samples**; no real-world phishing corpus was used
- Binary accuracy saturation means the dataset does not stress the classifier
- Threshold values (0.35 per-channel, 0.45 abstention floor) are hand-tuned, not learned
- The confusable-character table is practical, not exhaustive over Unicode
- Prior-art review was limited to publicly searchable sources

---

## 10. Suggested Next Steps

1. **Evaluate on real phishing data** (PhishTank / OpenPhish feeds) — the single highest-value improvement to the evidence base
2. **Harden the synthetic generator** — reuse *verbatim* real brand titles in cross-brand samples so binary accuracy stops saturating and the consistency feature's contribution becomes visible in that metric too
3. **Learn the thresholds** rather than hand-tuning them
4. **Expand the brand set** well beyond 19 to test open-set generalization
5. **Formal prior-art search** by a patent professional before any filing