"""AI Customer Service Chatbot — minimal FastAPI MVP.

Serves a clean HTML chat box at GET / and a JSON chat endpoint at POST /chat.

Two reply modes:
  1. AI mode  — if OPENAI_API_KEY is set, an LLM (OpenAI chat completions)
                generates the reply.
  2. Fallback — otherwise, or if the LLM call fails, a deterministic
                keyword-matcher answers from a canned intent table.

The key is read from the environment / .env and is NEVER logged or committed.
"""

from __future__ import annotations

import os
import re

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

try:
    from dotenv import load_dotenv

    load_dotenv()
except Exception:  # python-dotenv is optional at runtime
    pass

try:
    from openai import OpenAI
except Exception:
    OpenAI = None

app = FastAPI(title="AI Customer Service Chatbot")


# --------------------------------------------------------------------------- #
# Deterministic fallback intent matching
# --------------------------------------------------------------------------- #

INTENTS: list[tuple[str, list[str], str]] = [
    (
        "greeting",
        ["hello", "hi", "hey", "good morning", "good afternoon", "good evening"],
        "Hello! Welcome to our support team. How can I help you today?",
    ),
    (
        "ordering",
        ["order", "place an order", "buy", "purchase", "add to cart"],
        "You can place an order directly on our website by adding items to your cart and checking out. If you need help with a specific product, let me know!",
    ),
    (
        "refund",
        ["refund", "money back", "return", "reimburse"],
        "We offer refunds within 30 days of purchase. To start a refund, reply with your order number and we'll get the process going right away.",
    ),
    (
        "shipping",
        ["shipping", "delivery", "track", "tracking", "ship"],
        "Standard shipping takes 3-5 business days, and express shipping takes 1-2 business days. Once your order ships, we'll email you a tracking link.",
    ),
    (
        "hours",
        ["hours", "open", "closed", "when are you", "business hours", "opening"],
        "Our support team is available Monday to Friday, 9am to 6pm (GMT). For anything urgent outside those hours, email support@example.com and we'll reply within 24 hours.",
    ),
    (
        "pricing",
        ["price", "pricing", "cost", "how much", "fee", "charge"],
        "Our pricing depends on the plan you choose. Visit the Pricing page for full details, or tell me what you're looking for and I can point you to the right option.",
    ),
    (
        "account",
        ["account", "login", "log in", "password", "reset password", "sign in", "register", "signup"],
        "You can reset your password from the login page using the 'Forgot password' link. If you're having trouble accessing your account, let me know your account email and we'll investigate.",
    ),
    (
        "cancel",
        ["cancel", "cancel my order", "cancellation"],
        "You can cancel an order before it ships. Reply with your order number and we'll cancel it right away, with a full refund.",
    ),
    (
        "human",
        ["agent", "human", "person", "representative", "real person", "speak to someone"],
        "I'll connect you with a human agent right away. Please hold while I transfer you, or email support@example.com and a representative will follow up shortly.",
    ),
    (
        "thanks",
        ["thank", "thanks", "appreciate", "great", "awesome", "helpful"],
        "You're very welcome! Is there anything else I can help you with?",
    ),
    (
        "goodbye",
        ["bye", "goodbye", "see you", "talk later", "farewell"],
        "Thanks for reaching out! Have a great day, and don't hesitate to come back if you need anything.",
    ),
]


def fallback_reply(message: str) -> str:
    """Return a canned answer for a customer message using keyword matching."""
    text = message.lower()
    for _, keywords, answer in INTENTS:
        for keyword in keywords:
            if re.search(rf"\b{re.escape(keyword)}\b", text):
                return answer
    return (
        "Thanks for your message — our team will get back to you shortly. "
        "If it's urgent, email support@example.com."
    )


def ai_reply(message: str) -> str:
    """Generate a reply using the OpenAI API. Raises on any failure."""
    if OpenAI is None:
        raise RuntimeError("openai package not installed")
    client = OpenAI()  # reads OPENAI_API_KEY from env
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a friendly, concise customer service assistant for a "
                    "small online store. Answer the customer's question helpfully "
                    "in 1-3 sentences."
                ),
            },
            {"role": "user", "content": message},
        ],
        max_tokens=150,
        temperature=0.4,
    )
    return resp.choices[0].message.content.strip()


# --------------------------------------------------------------------------- #
# Routes
# --------------------------------------------------------------------------- #


class ChatMessage(BaseModel):
    message: str


HTML_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AI Customer Service Chatbot</title>
<style>
  :root { color-scheme: light dark; }
  * { box-sizing: border-box; }
  body {
    margin: 0; min-height: 100vh; display: flex; align-items: center;
    justify-content: center; font-family: -apple-system, BlinkMacSystemFont,
    "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
  }
  .card {
    width: 100%; max-width: 420px; margin: 20px; border-radius: 16px;
    background: #fff; box-shadow: 0 20px 50px rgba(0,0,0,.25);
    overflow: hidden; display: flex; flex-direction: column; height: 560px;
  }
  .header {
    padding: 18px 20px; color: #fff; background: linear-gradient(135deg,#667eea,#764ba2);
  }
  .header h1 { margin: 0; font-size: 18px; }
  .header p { margin: 4px 0 0; font-size: 12px; opacity: .85; }
  .messages {
    flex: 1; overflow-y: auto; padding: 16px; display: flex;
    flex-direction: column; gap: 10px; background: #f7f8fc;
  }
  .bubble {
    max-width: 80%; padding: 10px 14px; border-radius: 14px; font-size: 14px;
    line-height: 1.4; white-space: pre-wrap; word-wrap: break-word;
  }
  .user { align-self: flex-end; background: #667eea; color: #fff;
          border-bottom-right-radius: 4px; }
  .bot  { align-self: flex-start; background: #e9ecf5; color: #222;
          border-bottom-left-radius: 4px; }
  .typing { font-style: italic; opacity: .7; }
  .inputbar { display: flex; border-top: 1px solid #e3e6f0; padding: 10px; gap: 8px; }
  .inputbar input {
    flex: 1; border: 1px solid #d6d9e6; border-radius: 24px; padding: 10px 14px;
    font-size: 14px; outline: none;
  }
  .inputbar input:focus { border-color: #667eea; }
  .inputbar button {
    border: none; border-radius: 24px; padding: 10px 18px; cursor: pointer;
    background: #667eea; color: #fff; font-size: 14px; font-weight: 600;
  }
  .inputbar button:disabled { opacity: .5; cursor: not-allowed; }
</style>
</head>
<body>
<div class="card">
  <div class="header">
    <h1>Support Chat</h1>
    <p id="mode">mode: <span id="modeLabel">checking…</span></p>
  </div>
  <div class="messages" id="messages"></div>
  <div class="inputbar">
    <input id="input" type="text" placeholder="Type a message…"
           autocomplete="off" autofocus>
    <button id="send">Send</button>
  </div>
</div>
<script>
  const messages = document.getElementById('messages');
  const input = document.getElementById('input');
  const sendBtn = document.getElementById('send');
  const modeLabel = document.getElementById('modeLabel');

  function addBubble(text, who) {
    const div = document.createElement('div');
    div.className = 'bubble ' + who;
    div.textContent = text;
    messages.appendChild(div);
    messages.scrollTop = messages.scrollHeight;
  }

  function setMode(mode) {
    modeLabel.textContent = mode;
  }

  async function send() {
    const text = input.value.trim();
    if (!text) return;
    addBubble(text, 'user');
    input.value = '';
    sendBtn.disabled = true;
    const typing = document.createElement('div');
    typing.className = 'bubble bot typing';
    typing.textContent = '…';
    messages.appendChild(typing);
    messages.scrollTop = messages.scrollHeight;
    try {
      const res = await fetch('/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ message: text })
      });
      const data = await res.json();
      typing.remove();
      addBubble(data.reply || 'No reply available.', 'bot');
    } catch (e) {
      typing.remove();
      addBubble('Sorry, something went wrong. Please try again.', 'bot');
    }
    sendBtn.disabled = false;
    input.focus();
  }

  sendBtn.addEventListener('click', send);
  input.addEventListener('keydown', (e) => {
    if (e.key === 'Enter') send();
  });

  fetch('/chat/mode')
    .then(r => r.json())
    .then(d => setMode(d.mode))
    .catch(() => setMode('fallback'));

  addBubble("Hi! I'm your customer service assistant. How can I help today?", 'bot');
</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return HTML_PAGE


@app.get("/chat/mode")
def chat_mode() -> JSONResponse:
    return JSONResponse({"mode": "ai" if os.getenv("OPENAI_API_KEY") else "fallback"})


@app.post("/chat")
def chat(body: ChatMessage) -> JSONResponse:
    message = (body.message or "").strip()
    if not message:
        return JSONResponse({"reply": "Please type a message so I can help you."})

    # Prefer the LLM when a key is configured; never let a failure break the chat.
    if os.getenv("OPENAI_API_KEY"):
        try:
            return JSONResponse({"reply": ai_reply(message), "mode": "ai"})
        except Exception:
            pass  # fall through to deterministic fallback

    return JSONResponse({"reply": fallback_reply(message), "mode": "fallback"})
