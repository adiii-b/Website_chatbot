from flask import Flask, render_template, jsonify, request, url_for, session, flash, redirect, Response, stream_with_context
import os, re, json, uuid
import numpy as np
from sentence_transformers import SentenceTransformer
from pymongo import MongoClient
import gridfs
from datetime import UTC, datetime
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from openai import OpenAI
import threading



#initializing
load_dotenv()

local_client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")


app = Flask(__name__)
app.secret_key = os.getenv("SECRET_KEY")

#DB
MONGO_URI = os.getenv("MONGO_URI") or "mongodb://localhost:27017/"
mongo_client = MongoClient(MONGO_URI)
db = mongo_client["chat_bot_db"]

chat_collection = db["chats"]
conversations = db["conversations"]
bots_collection = db["bots"]
fs = gridfs.GridFS(db)

#Qdrant
qdrant = QdrantClient(url="http://127.0.0.1:6333")


MODEL_NAME = "all-MiniLM-L6-v2"
TOP_K = 2
CONFIDENCE_THRESHOLD = 0.35

SEMANTIC_CACHE_THRESHOLD = 0.90
MAX_CACHE_CANDIDATES = 50
MAX_HISTORY_TURNS = 120
MAX_HISTORY_CHARS = 8000
MAX_CONTEXT_CHARS = 3000

#embedding
embedder = SentenceTransformer(MODEL_NAME)

def embed_query(q: str) -> np.ndarray:
    vec = embedder.encode([q], convert_to_numpy=True).astype("float32")
    norm = np.linalg.norm(vec, axis=1, keepdims=True)
    norm[norm == 0] = 1.0
    return vec / norm

#retrieval
def retrieve_context(bot_id: str, q: str, k: int = TOP_K):
    query_vec = embed_query(q)[0].tolist()

    try:
        results = qdrant.query_points(
            collection_name=f"bot_{bot_id}",
            query=query_vec,
            limit=k,
            with_payload=True
        )
    except Exception as e:
        print("Qdrant search failed:", e)
        return []

    output = []

    points = getattr(results, "points", results)

    for r in points:
        payload = r.payload or {}
        output.append({
            "id": str(r.id),
            "score": r.score,
            "text": payload.get("text", "[No content]")
        })

    return output

def build_context(results, max_chars: int = MAX_CONTEXT_CHARS):
    blocks, total, seen = [], 0, set()

    for r in results:
        if r["id"] in seen:
            continue
        seen.add(r["id"])

        block = f"{r['text']}"
        if total + len(block) > max_chars:
            break

        blocks.append(block)
        total += len(block)

    return "\n\n".join(blocks)

#memory
def _now_ts():
    return datetime.now(UTC).isoformat()

def create_session_id():
    return str(uuid.uuid4())

def get_history(session_id, bot_id):
    doc = conversations.find_one({"session_id": session_id, "bot_id": bot_id})
    return doc.get("history", []) if doc else []

def append_history(session_id, bot_id, role, content):
    conversations.update_one(
        {"session_id": session_id, "bot_id": bot_id},
        {
            "$setOnInsert": {"session_id": session_id, "bot_id": bot_id},
            "$push": {
                "history": {
                    "$each": [{"role": role, "content": content, "ts": _now_ts()}],
                    "$slice": -20
                }
            }
        },
        upsert=True
    )

def ask_llm_stream(question, context, history=None):
    messages = [
        {
            "role": "system",
            "content": (
                "You are a helpful assistant. Use ONLY the provided info to answer. "
                "Keep answers under 3 sentences. "
                "If the info does not contain the answer, say 'I don't have that information.'"
            )
        }
    ]

    for turn in (history or [])[-4:]:
        messages.append({"role": turn["role"], "content": turn["content"]})

    messages.append({
        "role": "user",
        "content": f"Info:\n{context}\n\nQuestion: {question}"
    })

    return local_client.chat.completions.create(
        model="fast-qwen",
        messages=messages,
        stream=True,
        max_tokens=200
    )

# routes
@app.route("/")
def home():
    return render_template("landing_page.html")

@app.route("/admin/login", methods=["GET", "POST"])
def admin_login():
    if request.method == "POST":
        username = request.form.get("username")
        password = request.form.get("password")

        # debug print (optional but useful)
        print(username, password)

        if username == "admin" and password == "admin":
            session["admin_logged_in"] = True
            return redirect("/admin/pipeline")
        else:
            flash("Invalid credentials", "error")
            return redirect("/admin/login")

    return render_template("login.html")

@app.route("/admin/pipeline")
def pipeline():
    data = list(bots_collection.find({}, {"_id": 0}))
    return render_template("admin_dashboard.html", data=data)

@app.route("/chat-ui")
def chat_ui():
    return render_template("chat.html")


@app.route("/bots", methods=["GET"])
def list_bots():
    bots = list(bots_collection.find({}, {"_id": 0}))
    return jsonify(bots)

@app.route("/create-bot", methods=["POST"])
def create_bot():
    body = request.json or {}
    start_url = body.get("start_url")

    bot_id = str(uuid.uuid4())
    bots_collection.insert_one({
        "bot_id": bot_id,
        "start_url": start_url,
        "status": "creating"
    })

    from scrapper import crawl_site
    from chunker import run_chunking_for_bot
    from vec_emb import run_embedding_for_bot

    def run_pipeline(bot_id, start_url):
        try:
            crawl_site(start_url=start_url, bot_id=bot_id)
            run_chunking_for_bot(bot_id)
            run_embedding_for_bot(bot_id)
            bots_collection.update_one(
                {"bot_id": bot_id},
                {"$set": {"status": "ready"}}
            )
        except Exception as e:
            print(f"Pipeline failed for bot {bot_id}:", e)
            bots_collection.update_one(
                {"bot_id": bot_id},
                {"$set": {"status": "error"}}
            )

    threading.Thread(target=run_pipeline, args=(bot_id, start_url), daemon=True).start()

    return jsonify({"bot_id": bot_id})

@app.route("/create-bot", methods=["GET"])
def create_bot_page():
    return render_template("chat.html")

@app.route("/bot/<bot_id>")
def bot_chat(bot_id):
    return render_template("chat.html")

@app.route("/chat", methods=["POST"])
def chat():
    data = request.json
    bot_id = data["bot_id"]
    question = data["message"]
    session_id = data.get("session_id") or create_session_id()

    import time as _time
    append_history(session_id, bot_id, "user", question)

    t0 = _time.time()
    history = get_history(session_id, bot_id)
    print(f"[TIMING] get_history: {_time.time()-t0:.2f}s")

    search_query = question
    if len(question.split()) <= 8 and history:
        last_turns = history[-4:]
        history_snippet = " ".join(t["content"] for t in last_turns)
        search_query = f"{history_snippet} {question}"

    t1 = _time.time()
    retrieved = retrieve_context(bot_id, search_query)
    print(f"[TIMING] retrieve_context (embed+qdrant): {_time.time()-t1:.2f}s")

    if not retrieved:
        def no_results():
            yield f"data: {json.dumps({'token': 'I could not find relevant information.', 'session_id': session_id, 'bot_id': bot_id, 'done': False})}\n\n"
            yield f"data: {json.dumps({'done': True, 'session_id': session_id, 'bot_id': bot_id})}\n\n"
        return Response(stream_with_context(no_results()), mimetype="text/event-stream")

    context = build_context(retrieved)
    t2 = _time.time()
    llm_stream = ask_llm_stream(question, context, history)
    print(f"[TIMING] llm stream init: {_time.time()-t2:.2f}s")

    def generate():
        full_answer = []
        try:
            for chunk in llm_stream:
                token = chunk.choices[0].delta.content or ""
                if token:
                    full_answer.append(token)
                    yield f"data: {json.dumps({'token': token, 'done': False, 'session_id': session_id, 'bot_id': bot_id})}\n\n"

            # Stream finished — save to DB
            answer = "".join(full_answer)
            append_history(session_id, bot_id, "assistant", answer)
            chat_collection.insert_one({
                "session_id": session_id,
                "bot_id": bot_id,
                "question": question,
                "answer": answer,
                "timestamp": datetime.now(UTC)
            })
        except Exception as e:
            print("Streaming error:", e)
            yield f"data: {json.dumps({'token': 'Error generating response.', 'done': False, 'session_id': session_id, 'bot_id': bot_id})}\n\n"
        finally:
            yield f"data: {json.dumps({'done': True, 'session_id': session_id, 'bot_id': bot_id})}\n\n"

    return Response(stream_with_context(generate()), mimetype="text/event-stream")

# ---------------- RUN ----------------
if __name__ == "__main__":
    app.run(debug=True, use_reloader=False)