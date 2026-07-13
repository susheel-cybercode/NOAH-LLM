#!/usr/bin/env python3
"""
NOAH API Server — OpenAI-compatible API

Endpoints:
    GET  /health              Health check
    GET  /v1/models           List models
    POST /v1/chat/completions Chat completion (OpenAI schema)

Usage:
    python noah_api.py --model-size tiny --port 8000
    ./start.sh  # with health-check polling
"""

import os
import sys
from pathlib import Path
from contextlib import asynccontextmanager
from typing import List

import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import uvicorn

from noah_model import NoahLLM, NoahConfig, NOAH_CONFIGS, NoahTokenizer


# ─── Pydantic Models ────────────────────────────────────────────

class Message(BaseModel):
    role: str = Field(..., max_length=32)
    content: str = Field(..., max_length=131072)


class ChatRequest(BaseModel):
    model: str = Field(default="noah", max_length=64)
    messages: List[Message] = Field(..., min_length=1, max_length=64)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: int = Field(default=256, ge=1, le=512)
    top_p: float = Field(default=0.9, ge=0.0, le=1.0)
    top_k: int = Field(default=40, ge=0, le=200)


class ChatChoice(BaseModel):
    index: int
    message: Message
    finish_reason: str


class ChatResponse(BaseModel):
    choices: List[ChatChoice]


# ─── Globals ─────────────────────────────────────────────────────

model = None
tokenizer = None
device = None
config = None


def load_model(model_size: str = "tiny"):
    global model, tokenizer, device, config

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok_path = Path("training_data") / "noah_tokenizer.json"
    if not tok_path.exists():
        raise RuntimeError("No tokenizer. Run: python noah_tokenizer.py")

    tokenizer = NoahTokenizer(str(tok_path))
    config = NoahConfig(**{**NOAH_CONFIGS[model_size].__dict__, "vocab_size": tokenizer.vocab_size})
    model = NoahLLM(config).to(device)

    best = Path(f"noah_{model_size}_best.pt")
    regular = Path(f"noah_{model_size}.pt")
    ckpt_path = best if best.exists() else regular

    if ckpt_path.exists():
        import noah_model
        torch.serialization.add_safe_globals([noah_model.NoahConfig])
        ck = torch.load(str(ckpt_path), map_location=device, weights_only=False)
        vs = ck.get("vocab_size", config.vocab_size)
        if vs != config.vocab_size:
            config = NoahConfig(**{**config.__dict__, "vocab_size": vs})
            model = NoahLLM(config).to(device)
        model.load_state_dict(ck["model_state_dict"])
        print(f"Loaded: {ckpt_path}")
    else:
        print(f"WARNING: No checkpoint found. Using random weights.")

    model.eval()
    print(f"NOAH API ready on {device} | "
          f"Vocab {tokenizer.vocab_size} | "
          f"Params {sum(p.numel() for p in model.parameters()):,}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_model(os.getenv("NOAH_MODEL_SIZE", "tiny"))
    yield
    global model, tokenizer, device, config
    model = tokenizer = device = config = None


app = FastAPI(title="NOAH LLM API", version="2.0.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


# ─── Endpoints ───────────────────────────────────────────────────

@app.get("/health")
async def health():
    return {"status": "ok", "model": "NOAH", "device": str(device)}


@app.get("/v1/models")
async def list_models():
    return {"object": "list", "data": [
        {"id": "noah-tiny",  "object": "model", "owned_by": "noah"},
        {"id": "noah-small", "object": "model", "owned_by": "noah"},
    ]}


@app.post("/v1/chat/completions")
async def chat_completions(req: ChatRequest):
    if model is None or tokenizer is None:
        raise HTTPException(503, "Model not loaded")

    parts = [f"{m.role}: {m.content}" for m in req.messages if m.content.strip()]
    prompt = "\n".join(parts) + "\nassistant:"

    max_ctx = min(config.max_seq_len - 50, 462)
    encoded = [tokenizer.cls_token_id] + tokenizer.encode(
        NoahTokenizer.sanitize_text(prompt))
    if len(encoded) > max_ctx:
        encoded = encoded[-max_ctx:]

    input_ids = torch.tensor([encoded], device=device)

    with torch.no_grad():
        out = model.generate(
            input_ids,
            max_tokens=min(req.max_tokens, 256),
            temperature=req.temperature,
            top_k=req.top_k,
            top_p=req.top_p,
            eos_token_id=tokenizer.sep_token_id,
        )

    resp = tokenizer.decode(out[0][len(input_ids[0]):].tolist())
    return {"choices": [{"index": 0,
                         "message": {"role": "assistant", "content": resp},
                         "finish_reason": "stop"}]}


# ─── Main ────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="NOAH API Server")
    p.add_argument("--model-size", choices=["tiny", "small", "medium", "large"], default="tiny")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8000)
    a = p.parse_args()

    if not (Path("training_data") / "noah_tokenizer.json").exists():
        print("ERROR: No tokenizer. Run: python noah_tokenizer.py")
        sys.exit(1)

    print(f"NOAH API on {a.host}:{a.port}")
    uvicorn.run(app, host=a.host, port=a.port)
