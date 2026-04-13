from pathlib import Path
import json
import uuid
import numpy as np
from sentence_transformers import SentenceTransformer
from datetime import datetime
from pymongo import MongoClient, ASCENDING
from pymongo.errors import PyMongoError
import gridfs
from io import BytesIO
import os
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointStruct

qdrant = QdrantClient(url="http://127.0.0.1:6333", timeout=120)

load_dotenv()
# OUTDIR = Path("embedded")
MODEL_NAME = "all-MiniLM-L6-v2"
BATCH_SIZE = 32

MONGO_URI = os.getenv("MONGO_URI")
MONGO_DBNAME = "chat_bot_db"
MONGO_CHUNKS_COLLECTION = "chunks"
MONGO_SINGLE_COLLECTION = "bundles"

FETCH_LIMIT = None

def load_chunks_from_mongo(bot_id: str,
                           uri: str = MONGO_URI,
                           dbname: str = MONGO_DBNAME,
                           collname: str = MONGO_CHUNKS_COLLECTION,
                           limit: int = FETCH_LIMIT):
    client = MongoClient(uri)
    db = client[dbname]
    coll = db[collname]

    total = coll.count_documents({"bot_id": bot_id})
    if total == 0:
        raise RuntimeError(f"No documents found for bot_id={bot_id} in {dbname}.{collname} - aborting.")

    cursor = coll.find({"bot_id": bot_id}, {"text": 1, "meta": 1, "_id": 0})
    if limit:
        cursor = cursor.limit(limit)

    items = []
    for doc in cursor:
        text = doc.get("text")
        meta = doc.get("meta") or {}
        if not text and isinstance(meta, dict) and meta.get("text"):
            text = meta.get("text")
        if not text:
            parts = [f"{k}: {v}" for k, v in (meta.items() if isinstance(meta, dict) else []) if isinstance(v, str) and v.strip()]
            text = " | ".join(parts) if parts else ""
        if isinstance(meta, dict):
            if "id" not in meta:
                inferred_id = meta.get("path") or meta.get("source") or f"mongo_chunk_{len(items)}"
                meta["id"] = str(inferred_id)
            meta["text"] = text
            meta["bot_id"] = bot_id
        else:
            meta = {"id": f"mongo_chunk_{len(items)}", "text": text, "bot_id": bot_id}
        items.append({"text": text, "meta": meta})

    print(f"Loaded {len(items)} chunks for bot {bot_id} from {dbname}.{collname} (total in coll for bot: {total}).")
    client.close()
    return items

def build_texts(chunks):
    texts = []
    for item in chunks:
        if isinstance(item, dict) and "text" in item:
            text = item["text"]
        elif isinstance(item, dict):
            parts = [f"{k}: {v}" for k, v in item.items() if isinstance(v, str) and v.strip()]
            text = " | ".join(parts) if parts else ""
        else:
            text = str(item)
        texts.append(text)
    print(f"Prepared {len(texts)} text chunks for embedding.")
    return texts

def build_ids_meta(chunks, texts, bot_id: str):
    ids = []
    meta = []
    seen = set()
    for i, item in enumerate(chunks):
        cid = None
        if isinstance(item, dict):
            meta_obj = item.get("meta", {})
            cid = meta_obj.get("id") or item.get("id") or item.get("path")
        cid = str(uuid.uuid4())
        if cid in seen:
            cid = f"{cid}_{i}"
        seen.add(cid)
        ids.append(cid)

        if isinstance(item, dict) and isinstance(item.get("meta"), dict) and item.get("meta"):
            entry_meta = dict(item["meta"])
        elif isinstance(item, dict):
            entry_meta = dict(item)
        else:
            entry_meta = {"raw": str(item)}

        entry_meta["id"] = cid
        entry_meta["text"] = texts[i]
        entry_meta["bot_id"] = bot_id
        meta.append(entry_meta)
    return ids, meta

def embed_texts(texts, model_name=MODEL_NAME, batch_size=BATCH_SIZE):
    model = SentenceTransformer(model_name)
    emb = model.encode(texts, batch_size=batch_size, show_progress_bar=True, convert_to_numpy=True)
    if not isinstance(emb, np.ndarray):
        emb = np.array(emb)
    return emb.astype("float32")

def normalize_embeddings(emb):
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    emb = emb / norms
    return emb.astype("float32")

    
def main_for_bot(bot_id: str):
    chunks = load_chunks_from_mongo(bot_id=bot_id)
    texts = build_texts(chunks)
    ids, meta = build_ids_meta(chunks, texts, bot_id)

    embeddings = embed_texts(texts)
    print("Embeddings generated. shape:", embeddings.shape)

    emb_norm = normalize_embeddings(embeddings)
    print("Embeddings normalized.")

    store_in_qdrant(emb_norm, ids, meta, bot_id)
    

def run_embedding_for_bot(bot_id: str):
    return main_for_bot(bot_id)

# if __name__ == "__main__":
#     import sys
#     if len(sys.argv) < 2:
#         print("Usage: python vec_emb.py <bot_id>")
#         sys.exit(1)
#     bot_id_cli = sys.argv[1]
#     main_for_bot(bot_id_cli)


def store_in_qdrant(embeddings, ids, meta, bot_id):
    collection_name = f"bot_{bot_id}"

    dim = embeddings.shape[1]

    # Create collection (delete first if exists)
    existing = [c.name for c in qdrant.get_collections().collections]
    if collection_name in existing:
        qdrant.delete_collection(collection_name)

    qdrant.create_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(
            size=dim,
            distance=Distance.COSINE
        )
    )

    points = [
        PointStruct(
            id=ids[i],
            vector=embeddings[i].tolist(),
            payload={
                "text": meta[i].get("text", ""),
                "source": meta[i].get("source", ""),
                "bot_id": bot_id
            }
        )
        for i in range(len(ids))
    ]

    qdrant.upsert(
        collection_name=collection_name,
        points=points
    )

    print(f"✅ Stored {len(points)} embeddings in Qdrant ({collection_name})")