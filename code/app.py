"""
app.py
------
FastAPI backend wrapping detector.py's detect() function.

CHANGES FROM THE ORIGINAL:
- The response now exposes the new mechanism's output, not just a label:
  matched_brand, identity_consistency_score, per-channel votes, the IDN/
  homograph flag, and an explicit "abstain" case (INSUFFICIENT_CONFIDENCE)
  the original API had no way to represent -- it always returned a forced
  genuine/impersonation guess.
- official_brands (19 reference embeddings) is loaded ONCE at server
  startup via the lifespan hook, not on every request -- detector.detect()
  accepts a pre-loaded official_brands dict for exactly this reason.
"""

from contextlib import asynccontextmanager
from typing import Dict, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

import detector

# ---------------------------------------------------------------------------
# Load heavy resources ONCE at server startup, not on every request.
# Note: detector.py's CLIP model + trained classifier are already loaded at
# IMPORT time (module-level code in detector.py) -- the one thing left to
# do here is compute the 19 official brand reference embeddings, which is
# the same fresh-from-homepage.png computation build_features.py uses.
# ---------------------------------------------------------------------------
resources = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("Loading official brand references (computing CLIP embeddings)...")
    resources["official_brands"] = detector.load_official_brands()
    print(f"Ready to accept requests. Loaded brands: {', '.join(resources['official_brands'].keys())}")
    yield
    resources.clear()


app = FastAPI(
    title="Brand Impersonation Detection API",
    description=(
        "Detects whether a website is impersonating a known brand, using a "
        "multi-channel identity consistency mechanism (visual, domain, "
        "textual, and structural signals) rather than a single visual match."
    ),
    version="2.0.0",
    lifespan=lifespan,
)

# Allow the frontend (served from a different port/file) to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Request / response schemas
# ---------------------------------------------------------------------------
class DetectRequest(BaseModel):
    url: str = Field(..., examples=["https://www.amazon.in"])


class ChannelVote(BaseModel):
    brand: Optional[str] = Field(None, description="Brand this channel voted for, or null if it abstained")
    score: float = Field(..., description="This channel's confidence in its vote, 0-1")


class DetectResponse(BaseModel):
    url: str
    matched_brand: str = Field(..., description="Brand identity discovered by the multi-channel mechanism")
    verdict: str = Field(..., description="GENUINE, IMPERSONATION, or INSUFFICIENT_CONFIDENCE")
    confidence: float = Field(..., description="Confidence in the verdict, 0-1")
    confidence_percent: str = Field(..., description="Same confidence, formatted e.g. '88.3%'")
    abstain: bool = Field(..., description="True if no channel reached the minimum confidence to trust a verdict")
    identity_consistency_score: float = Field(
        ..., description="How much the 4 independent identity channels agree (1.0 = full agreement)"
    )
    max_channel_confidence: float
    is_idn: bool = Field(..., description="True if the domain uses punycode/IDN encoding")
    idn_gap: float = Field(
        ..., description="Gap between how much the domain LOOKS like the brand vs literally IS the brand's domain"
    )
    has_form: bool
    channel_votes: Dict[str, ChannelVote] = Field(
        ..., description="What each of the 4 independent channels (visual, domain, text, form) voted for"
    )
    detection_time_seconds: float


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get("/health")
def health_check():
    brands_loaded = len(resources.get("official_brands", {}))
    return {
        "status": "ok",
        "message": "Brand Impersonation Detection API is running.",
        "brands_loaded": brands_loaded,
    }


@app.get("/brands")
def list_brands():
    """Returns the list of known brands this system can currently protect against."""
    if "official_brands" not in resources:
        raise HTTPException(status_code=503, detail="Server is still starting up.")
    return {"brands": sorted(resources["official_brands"].keys())}


@app.post("/detect", response_model=DetectResponse)
def detect_url(request: DetectRequest):
    url = request.url.strip()

    if not url:
        raise HTTPException(status_code=400, detail="URL cannot be empty.")

    if "official_brands" not in resources:
        raise HTTPException(status_code=503, detail="Server is still starting up.")

    try:
        result = detector.detect(url, official_brands=resources["official_brands"])
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Detection failed: {e}")

    return DetectResponse(
        url=result["url"],
        matched_brand=result["matched_brand"],
        verdict=result["verdict"],
        confidence=result["confidence"],
        confidence_percent=f"{result['confidence'] * 100:.1f}%",
        abstain=result["abstain"],
        identity_consistency_score=result["identity_consistency_score"],
        max_channel_confidence=result["max_channel_confidence"],
        is_idn=result["is_idn"],
        idn_gap=result["idn_gap"],
        has_form=result["has_form"],
        channel_votes={
            name: ChannelVote(brand=vote["brand"], score=vote["score"])
            for name, vote in result["channel_votes"].items()
        },
        detection_time_seconds=result["detection_time_seconds"],
    )