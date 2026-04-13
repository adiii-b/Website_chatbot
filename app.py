from flask import Flask, render_template, jsonify, request, url_for, session, flash, redirect
import os, re, json, uuid
import numpy as np
from sentence_transformers import SentenceTransformer
from pymongo import MongoClient
import gridfs
from datetime import UTC, datetime
from llama_index.core.prompts import PromptTemplate
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from groq import Groq
import threading



#initializing
load_dotenv()

groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))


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
TOP_K = 3
CONFIDENCE_THRESHOLD = 0.35

SEMANTIC_CACHE_THRESHOLD = 0.90
MAX_CACHE_CANDIDATES = 50
MAX_HISTORY_TURNS = 120
MAX_HISTORY_CHARS = 8000
MAX_CONTEXT_CHARS = 12000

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

#prompt
qa_template = PromptTemplate("""
You are a helpful assistant.
Answer using ONLY the provided context.

CONTEXT:
{context_str}

QUESTION:
{query_str}

ANSWER:
""")

def ask_llm(question, context, history=None):
    messages = [
        {
            "role": "system",
            "content": (
                "You are a helpful assistant. Answer using ONLY the provided context. "
                "Be concise and conversational. "
                "If you don't have enough information to answer, say something natural like "
                "'I don't have information on that' or 'I'm not sure about that' — "
                "never mention 'context', 'provided context', or any technical terms to the user."
            )
        }
    ]

    for turn in (history or [])[-10:]:
        messages.append({
            "role": turn["role"],
            "content": turn["content"]
        })

    messages.append({
        "role": "user",
        "content": f"Context:\n{context}\n\nQuestion: {question}"
    })

    for attempt in range(2):
        try:
            response = groq_client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=messages
            )
            return response.choices[0].message.content.strip()

        except Exception as e:
            err = str(e)
            print(f"Groq error (attempt {attempt+1}):", err)
            if "429" in err or "rate_limit" in err.lower():
                if attempt == 0:
                    import time; time.sleep(5)
                    continue
                return "The AI service is temporarily rate-limited. Please try again in a moment."
            return "Error generating response."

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

    append_history(session_id, bot_id, "user", question)

    history = get_history(session_id, bot_id)

    # augment short/vague follow-up questions with recent history before searching Qdrant
    search_query = question
    if len(question.split()) <= 8 and history:
        last_turns = history[-4:]
        history_snippet = " ".join(t["content"] for t in last_turns)
        search_query = f"{history_snippet} {question}"

    retrieved = retrieve_context(bot_id, search_query)
    context = build_context(retrieved)

    answer = ask_llm(question, context, history)

    if not retrieved:
        return jsonify({
            "response": "I couldn't find relevant information.",
            "session_id": session_id,
            "bot_id": bot_id
        })

    append_history(session_id, bot_id, "assistant", answer)

    chat_collection.insert_one({
        "session_id": session_id,
        "bot_id": bot_id,
        "question": question,
        "answer": answer,
        "timestamp": datetime.now(UTC)
    })

    return jsonify({
        "response": answer,
        "session_id": session_id,
        "bot_id": bot_id
    })

# ---------------- RUN ----------------
if __name__ == "__main__":
    app.run(debug=True, use_reloader=False)