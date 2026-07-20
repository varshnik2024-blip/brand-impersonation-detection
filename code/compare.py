import os
import tempfile
import numpy as np
import torch
import clip
from PIL import Image
from playwright.sync_api import sync_playwright

# ----------------------------
# Load CLIP model
# ----------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"
model, preprocess = clip.load("ViT-B/32", device=device)

EMBEDDINGS_FOLDER = "embeddings"


def get_embedding(image_path):
    image = preprocess(Image.open(image_path)).unsqueeze(0).to(device)

    with torch.no_grad():
        embedding = model.encode_image(image)

    embedding = embedding.cpu().numpy()[0]

    # Normalize
    embedding = embedding / np.linalg.norm(embedding)

    return embedding


# ----------------------------
# Input website
# ----------------------------
url = input("Enter website URL: ").strip()

if not url.startswith("http"):
    url = "https://" + url


# ----------------------------
# Take screenshot
# ----------------------------
with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as temp:

    screenshot_path = temp.name

with sync_playwright() as p:

    browser = p.chromium.launch(headless=False)

    page = browser.new_page(viewport={"width": 1280, "height": 720})

    page.goto(
        url,
        wait_until="domcontentloaded",
        timeout=60000
    )

    page.wait_for_timeout(5000)

    page.screenshot(
        path=screenshot_path,
        full_page=True
    )

    browser.close()


# ----------------------------
# Generate embedding
# ----------------------------
query_embedding = get_embedding(screenshot_path)

best_brand = None
best_score = -1

for file in os.listdir(EMBEDDINGS_FOLDER):

    if not file.endswith(".npy"):
        continue

    brand = file.replace(".npy", "")

    official_embedding = np.load(
        os.path.join(EMBEDDINGS_FOLDER, file)
    )[0]

    official_embedding = official_embedding / np.linalg.norm(official_embedding)

    score = np.dot(query_embedding, official_embedding)

    print(f"{brand}: {score:.4f}")

    if score > best_score:
        best_score = score
        best_brand = brand


print("\n==========================")
print("Most Similar Brand :", best_brand)
print("Similarity Score   :", round(best_score, 4))
print("==========================")