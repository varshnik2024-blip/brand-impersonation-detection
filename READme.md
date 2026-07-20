# AI-Based Brand Impersonation Detection

A machine learning system that detects whether a website is impersonating a known brand, by comparing its visual and textual identity against the brand's official website.

Given any URL, it returns a clean result:

```
Website:     https://goog1e-login.xyz
Brand:       Google
Prediction:  Brand Impersonation Detected
Confidence:  97%
```

## How it works

Rather than relying on a single check, the system compares 4 independent signals between the target site and each known official brand:

| Signal | Method | What it catches |
|---|---|---|
| **Screenshot similarity** | CLIP image embeddings + cosine similarity | Visual clones of the homepage |
| **Favicon similarity** | Perceptual hashing (pHash) | Copied/resized favicon icons |
| **Title similarity** | Levenshtein (edit) distance | Fake page titles ("Verify Your Account") |
| **Domain similarity** | Levenshtein (edit) distance | Typosquatting (e.g. `amaz0n.in`) |

These 4 scores are combined into a feature vector and fed into a trained Logistic Regression classifier, which outputs a Genuine/Impersonation prediction with a confidence score.

## Architecture

```
 Target URL
     │
     ▼
┌─────────────────────────────┐
│  Live capture (Playwright)   │  screenshot, favicon, title, domain
└─────────────────────────────┘
     │
     ▼
┌─────────────────────────────┐
│  Compare vs. each official   │  CLIP + pHash + edit-distance
│  brand (feature_utils.py)    │
└─────────────────────────────┘
     │
     ▼
┌─────────────────────────────┐
│  Trained classifier          │  Logistic Regression
│  (models/detector_model.pkl) │
└─────────────────────────────┘
     │
     ▼
  Brand / Prediction / Confidence
     │
     ▼
  FastAPI (app.py) ──► Frontend (frontend/index.html)
```

## Project structure

```
Brand-Impersonation-Detection/
│
├── brands.csv                      # List of official brands + domains
├── requirements.txt
│
├── code/
│   ├── collect_dataset.py          # Scrapes official brand homepages (Playwright)
│   ├── generate_embeddings.py      # Builds CLIP embeddings for each brand
│   ├── generate_suspicious_samples.py  # Generates synthetic impersonation samples
│   ├── feature_utils.py            # Core similarity-scoring functions
│   ├── build_features.py           # Builds the labeled feature dataset (features.csv)
│   ├── train_model.py              # Trains the classifier
│   ├── evaluate_model.py           # Leave-one-brand-out evaluation (no data leakage)
│   ├── analyze_features.py         # Per-signal / per-brand effectiveness analysis
│   ├── detector.py                 # Final end-to-end detection pipeline
│   └── app.py                      # FastAPI backend
│
├── frontend/
│   └── index.html                  # Web UI
│
├── dataset/
│   ├── official/<brand>/           # Real homepage screenshot, favicon, metadata
│   ├── suspicious/<brand>_fake_N/  # Synthetic impersonation samples
│   └── features.csv                # Final labeled feature dataset
│
├── embeddings/<brand>.npy          # CLIP embeddings, one per brand
└── models/detector_model.pkl       # Trained classifier
```

## Setup

```bash
python -m venv venv
venv\Scripts\activate          # Windows
pip install -r requirements.txt
playwright install chromium
```

## Running the full pipeline (in order)

```bash
python code/collect_dataset.py            # Scrape official brand data
python code/generate_embeddings.py        # Build CLIP embeddings
python code/generate_suspicious_samples.py # Generate synthetic fake samples
python code/build_features.py             # Build the labeled feature dataset
python code/train_model.py                # Train the classifier
python code/evaluate_model.py             # Honest, leakage-free evaluation
python code/analyze_features.py           # Per-signal effectiveness breakdown
```

## Running the app

```bash
cd code
uvicorn app:app --reload
```

Then open `frontend/index.html` in a browser. The frontend calls the API at `http://127.0.0.1:8000`.

## Adding more brands

1. Add a row to `brands.csv`: `brand,domain`
2. Re-run the pipeline above, in order, from `collect_dataset.py` onward.

No code changes are needed — every script reads brands dynamically.

## Results

Evaluated using **leave-one-brand-out cross-validation** (each brand is tested only by a model that never trained on that brand, avoiding data leakage):

- 19 brands, 114 samples (19 genuine, 95 synthetic impersonation)
- **0 missed impersonation attempts, 0 false flags on genuine sites**
- Domain and title similarity are the strongest individual signals; screenshot/favicon similarity are weaker in the current synthetic dataset (see `analyze_features.py` output for details)

## Known limitations

- Trained on **synthetically generated** impersonation samples (visually distorted clones + typosquat domains), not real-world phishing data — by design, per project constraints.
- Screenshot/favicon similarity currently contribute less to predictions than title/domain similarity, since the synthetic fakes are visually close to the originals. This may not hold for real-world phishing sites of varying visual quality.
- Small dataset (~19 brands). More brands and more varied synthetic distortion levels would improve robustness.

## Tech stack

Playwright · CLIP (OpenAI) · scikit-learn · FastAPI · Pillow · imagehash · python-Levenshtein
