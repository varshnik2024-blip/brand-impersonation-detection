"""
app.py

FastAPI backend for the Brand Impersonation Detection system.

Loads all models/reference data ONCE at startup, then serves fast
predictions for any number of incoming requests.

Run:
    uvicorn app:app --reload

Then open:
    http://127.0.0.1:8000/docs   (interactive API docs)

Endpoints:
    GET  /health          -> simple health check
    POST /detect           -> { "url": "https://..." } -> prediction result
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

import detector

# ---------------------------------------------------------------------------
# Load all heavy resources (CLIP model, brand embeddings, classifier) ONCE
# when the server starts, not on every request.
# ---------------------------------------------------------------------------
resources = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("Loading detection resources (CLIP model, brand data, classifier)...")
    resources["data"] = detector.load_resources()
    print("Ready to accept requests.")
    yield
    resources.clear()


app = FastAPI(
    title="Brand Impersonation Detection API",
    description="Detects whether a website is impersonating a known brand.",
    version="1.0.0",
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


class DetectResponse(BaseModel):
    website: str
    brand: str
    prediction: str
    confidence: str


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get("/health")
def health_check():
    return {"status": "ok", "message": "Brand Impersonation Detection API is running."}


@app.post("/detect", response_model=DetectResponse)
def detect_url(request: DetectRequest):
    url = request.url.strip()

    if not url:
        raise HTTPException(status_code=400, detail="URL cannot be empty.")

    if not (url.startswith("http://") or url.startswith("https://")):
        url = "https://" + url

    try:
        result = detector.detect(url, resources=resources["data"])
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Detection failed: {e}")

    return DetectResponse(
        website=result["url"],
        brand=result["brand"],
        prediction=result["prediction"],
        confidence=f"{result['confidence']}%",
    )
