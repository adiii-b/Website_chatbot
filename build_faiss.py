from pathlib import Path
import numpy as np
import json

from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance
from qdrant_client import QdrantClient

qdrant_client = QdrantClient(path="qdrant_storage")
COLLECTION_NAME = "website_docs"

OUTDIR = Path("embedded")

# Load embeddings + metadata
embeddings = np.load(OUTDIR / "embeddings.npy")

with (OUTDIR / "ids.json").open("r", encoding="utf-8") as f:
    ids = json.load(f)

with (OUTDIR / "meta.json").open("r", encoding="utf-8") as f:
    meta = json.load(f)

print(f"Loaded embeddings: {embeddings.shape}, ids: {len(ids)}, meta: {len(meta)}")

# Initialize Qdrant (local persistent storage)
client = QdrantClient(path="qdrant_storage")

COLLECTION_NAME = "website_docs"

dim = embeddings.shape[1]

# Create collection
client.recreate_collection(
    collection_name=COLLECTION_NAME,
    vectors_config=VectorParams(
        size=dim,
        distance=Distance.COSINE
    )
)

# Prepare points
points = []
for i, (embedding, m) in enumerate(zip(embeddings, meta)):
    points.append({
        "id": i,
        "vector": embedding.tolist(),  # IMPORTANT
        "payload": {
            "text": m.get("text", ""),
            "source": m.get("source", "")
        }
    })

# Upload to Qdrant
client.upsert(
    collection_name=COLLECTION_NAME,
    points=points
)

print("✅ Qdrant collection built successfully")