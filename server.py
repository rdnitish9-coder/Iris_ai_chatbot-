import hashlib
import os
import secrets
import sqlite3
import sys
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from langchain_core.messages import AIMessageChunk, HumanMessage
from starlette.middleware.sessions import SessionMiddleware

BASE_DIR = Path(__file__).resolve().parent
PARENT_DIR = BASE_DIR.parent

for p in (str(BASE_DIR), str(PARENT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from trial1 import current_location_ctx, work

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.add_middleware(
    SessionMiddleware,
    secret_key=os.environ.get("SECRET_KEY", "iris-super-secret-key-change-me"),
    max_age=60 * 60 * 24 * 7,  # 7 days
    same_site="lax",
    https_only=False,  # Local HTTP ke liye False; HTTPS deploy par True karna
)

DB_PATH = BASE_DIR / "users.db"


def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with get_db() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                salt TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)


init_db()


def hash_password(password: str, salt: str) -> str:
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 100_000)
    return dk.hex()


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.get("/")
def serve_landing():
    return FileResponse(BASE_DIR / "landing.html")


@app.get("/landing.html")
def serve_landing_alias():
    return FileResponse(BASE_DIR / "landing.html")


@app.get("/chatbot.html")
def serve_chatbot():
    return FileResponse(BASE_DIR / "chatbot.html")


@app.post("/signup")
async def signup(req: Request):
    data = await req.json()
    username = (data.get("username") or "").strip().lower()
    password = data.get("password") or ""

    if len(username) < 3:
        raise HTTPException(status_code=400, detail="Username must be at least 3 characters")
    if len(password) < 4:
        raise HTTPException(status_code=400, detail="Password must be at least 4 characters")

    salt = secrets.token_hex(16)
    pw_hash = hash_password(password, salt)

    try:
        with get_db() as conn:
            conn.execute(
                "INSERT INTO users (username, password_hash, salt) VALUES (?, ?, ?)",
                (username, pw_hash, salt),
            )
    except sqlite3.IntegrityError:
        raise HTTPException(status_code=409, detail="Username already exists")

    req.session["user"] = username
    return {"ok": True, "user": username}


@app.post("/login")
async def login(req: Request):
    data = await req.json()
    username = (data.get("username") or "").strip().lower()
    password = data.get("password") or ""

    with get_db() as conn:
        row = conn.execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone()

    if not row or hash_password(password, row["salt"]) != row["password_hash"]:
        raise HTTPException(status_code=401, detail="Invalid username or password")

    req.session["user"] = username
    return {"ok": True, "user": username}


@app.post("/logout")
async def logout(req: Request):
    req.session.clear()
    return {"ok": True}


@app.get("/me")
async def me(req: Request):
    user = req.session.get("user")
    if not user:
        raise HTTPException(status_code=401, detail="Not authenticated")
    return {"user": user}


def _extract_location(data: dict) -> dict | None:
    raw_loc = data.get("location")
    if isinstance(raw_loc, dict) and raw_loc.get("lat") is not None and raw_loc.get("lon") is not None:
        return {
            "lat": raw_loc["lat"],
            "lon": raw_loc["lon"],
            "accuracy": raw_loc.get("accuracy"),
        }
    if data.get("lat") is not None and data.get("lon") is not None:
        return {
            "lat": data["lat"],
            "lon": data["lon"],
            "accuracy": data.get("accuracy"),
        }
    return None


@app.post("/chat")
async def chat(req: Request):
    user = req.session.get("user")
    if not user:
        raise HTTPException(status_code=401, detail="Please login first")

    data = await req.json()
    raw_thread = str(data.get("thread_id", "1"))
    scoped_thread_id = f"{user}:{raw_thread}"
    location_payload = _extract_location(data)

    config = {"configurable": {"thread_id": scoped_thread_id}}
    state = {"messages": [HumanMessage(content=data["message"])]}

    def gen():
        token = current_location_ctx.set(location_payload)
        try:
            for chunk, meta in work.stream(state, config=config, stream_mode="messages"):
                if (
                    meta.get("langgraph_node") == "chat_node"
                    and isinstance(chunk, AIMessageChunk)
                    and chunk.content
                ):
                    yield chunk.content
        except Exception as exc:
            print("STREAM ERROR:", repr(exc), flush=True)
            raise
        finally:
            current_location_ctx.reset(token)

    return StreamingResponse(gen(), media_type="text/plain; charset=utf-8")
