from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

client = QdrantClient(":memory:")

COLLECTION_NAME = "website_docs"

def create_collection(vector_size):
    client.recreate_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(
            size=vector_size,
            distance=Distance.COSINE
        )
    )

def add_embeddings(embeddings, texts):
    BATCH_SIZE = 50  # you can tweak this (30–100)

    for i in range(0, len(embeddings), BATCH_SIZE):
        batch_embeddings = embeddings[i:i+BATCH_SIZE]
        batch_texts = texts[i:i+BATCH_SIZE]

        points = []
        for j, (embedding, text) in enumerate(zip(batch_embeddings, batch_texts)):
            points.append({
                "id": i + j,  # keep IDs unique across batches
                "vector": embedding,
                "payload": {"text": text}
            })

        client.upsert(
            collection_name=COLLECTION_NAME,
            points=points
        )

        print(f"Inserted batch {i // BATCH_SIZE}")

def search(query_embedding, k=5):
    results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_embedding,
        limit=k
    )

    return [r.payload["text"] for r in results.points]