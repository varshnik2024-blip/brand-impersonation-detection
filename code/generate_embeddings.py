import os
import numpy as np
import torch
import clip
from PIL import Image

# Load CLIP model
device = "cuda" if torch.cuda.is_available() else "cpu"
model, preprocess = clip.load("ViT-B/32", device=device)

DATASET_FOLDER = "dataset/official"
OUTPUT_FOLDER = "embeddings"

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

for brand in os.listdir(DATASET_FOLDER):

    image_path = os.path.join(DATASET_FOLDER, brand, "homepage.png")

    if not os.path.exists(image_path):
        continue

    print(f"Processing {brand}...")

    image = preprocess(Image.open(image_path)).unsqueeze(0).to(device)

    with torch.no_grad():
        embedding = model.encode_image(image)

    embedding = embedding.cpu().numpy()

    np.save(
        os.path.join(OUTPUT_FOLDER, f"{brand}.npy"),
        embedding
    )

    print(f"✓ Saved embedding for {brand}")

print("\nAll embeddings generated successfully!")