#!/usr/bin/env python3
"""
NOAH LLM — Transformer Architecture

A from-scratch decoder-only transformer for personal AI.
Pre-norm GPT-style with weight-tied embeddings, causal attention, and
top-k/top-p sampling.

Author: susheel-cybercode
License: MIT
"""

import math
import re
from typing import List, Optional, Tuple
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset

from tokenizers import Tokenizer


# ─── Configuration ────────────────────────────────────────────────

@dataclass
class NoahConfig:
    """Model hyperparameters."""
    name: str
    vocab_size: int = 4096
    d_model: int = 128
    n_layers: int = 3
    n_heads: int = 4
    d_ff: int = 512
    max_seq_len: int = 256
    dropout: float = 0.1

    @property
    def params_count(self) -> int:
        embed = self.vocab_size * self.d_model  # tied with output
        pos = self.max_seq_len * self.d_model
        attn = 4 * self.d_model * self.d_model
        ff = 2 * self.d_model * self.d_ff
        ln = 4 * self.d_model * 2  # 2 norms × (gain + bias) per block
        return embed + pos + self.n_layers * (attn + ff + ln)


NOAH_CONFIGS = {
    "tiny":   NoahConfig("tiny",   vocab_size=4096, d_model=128, n_layers=3,  n_heads=4,  d_ff=512,  max_seq_len=256),
    "small":  NoahConfig("small",  vocab_size=4096, d_model=256, n_layers=4,  n_heads=4,  d_ff=1024, max_seq_len=512),
    "medium": NoahConfig("medium", vocab_size=8192, d_model=512, n_layers=8,  n_heads=8,  d_ff=2048, max_seq_len=1024),
    "large":  NoahConfig("large",  vocab_size=8192, d_model=768, n_layers=12, n_heads=12, d_ff=3072, max_seq_len=2048),
}


# ─── Text Sanitization ───────────────────────────────────────────

def sanitize_text(text: str) -> str:
    """Strip control characters and cap length to prevent DoS."""
    text = re.sub(r'[\x00-\x1F\x7F-\x9F]', '', text)
    return text[:262144] if len(text) > 262144 else text


# ─── Tokenizer Wrapper ────────────────────────────────────────────

class NoahTokenizer:
    """Wraps a HuggingFace BPE tokenizer with special token accessors."""

    def __init__(self, tokenizer_path: str):
        self.tokenizer = Tokenizer.from_file(tokenizer_path)
        self.vocab_size = self.tokenizer.get_vocab_size()
        self.pad_token_id = self._get("[PAD]", 0)
        self.unk_token_id = self._get("[UNK]", 0)
        self.cls_token_id = self._get("[CLS]", 1)
        self.sep_token_id = self._get("[SEP]", 2)
        self.mask_token_id = self._get("", 3)

    def _get(self, token: str, default: int) -> int:
        tid = self.tokenizer.token_to_id(token)
        return tid if tid is not None else default

    @staticmethod
    def sanitize_text(text: str) -> str:
        return sanitize_text(text)

    def encode(self, text: str) -> List[int]:
        return self.tokenizer.encode(sanitize_text(text)).ids

    def decode(self, ids: List[int]) -> str:
        return self.tokenizer.decode(ids)

    def __call__(self, text: str) -> List[int]:
        return self.encode(text)


# ─── Transformer Modules ────────────────────────────────────────

class MultiHeadAttention(nn.Module):
    """Multi-head causal self-attention with optional KV-cache."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None,
                kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
                ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        B, S, _ = x.shape
        q = self.w_q(x).view(B, S, self.n_heads, self.d_k).transpose(1, 2)
        k = self.w_k(x).view(B, S, self.n_heads, self.d_k).transpose(1, 2)
        v = self.w_v(x).view(B, S, self.n_heads, self.d_k).transpose(1, 2)

        if kv_cache is not None:
            k = torch.cat([kv_cache[0], k], dim=2)
            v = torch.cat([kv_cache[1], v], dim=2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_k)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))

        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        ctx = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, S, self.d_model)
        return self.w_o(ctx), (k, v)


class FeedForward(nn.Module):
    """Position-wise feed-forward with GELU."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(self.dropout(F.gelu(self.w1(x))))


class TransformerBlock(nn.Module):
    """Pre-norm transformer block: norm → attn → residual → norm → ffn → residual."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ffn = FeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None,
                kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
                ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        a, cache = self.attn(self.norm1(x), mask, kv_cache)
        x = x + self.dropout(a)
        x = x + self.dropout(self.ffn(self.norm2(x)))
        return x, cache


# ─── Model ──────────────────────────────────────────────────────

class NoahLLM(nn.Module):
    """NOAH — decoder-only transformer language model."""

    def __init__(self, config: NoahConfig):
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.position_embedding = nn.Embedding(config.max_seq_len, config.d_model)
        self.blocks = nn.ModuleList([
            TransformerBlock(config.d_model, config.n_heads, config.d_ff, config.dropout)
            for _ in range(config.n_layers)
        ])
        self.norm = nn.LayerNorm(config.d_model)
        self.output = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.output.weight = self.token_embedding.weight  # weight tying
        self.dropout = nn.Dropout(config.dropout)
        self._init_weights()

    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.normal_(p, mean=0.0, std=0.02)

    def _make_mask(self, S: int, total: int, device: torch.device) -> torch.Tensor:
        return torch.tril(torch.ones(S, total, device=device), diagonal=total - S).unsqueeze(0).unsqueeze(0)

    def forward(self, x: torch.Tensor,
                kv_caches: Optional[List] = None,
                start_pos: int = 0) -> torch.Tensor:
        B, S = x.shape
        device = x.device
        pos = torch.arange(start_pos, start_pos + S, device=device).unsqueeze(0)
        pos = pos.clamp(max=self.config.max_seq_len - 1)
        x = self.token_embedding(x) + self.position_embedding(pos)
        x = self.dropout(x)

        mask = self._make_mask(S, start_pos + S, device)
        for block in self.blocks:
            x, _ = block(x, mask, kv_caches[0] if kv_caches else None)

        return self.output(self.norm(x))

    @torch.no_grad()
    def generate(self, input_ids: torch.Tensor, max_tokens: int = 100,
                 temperature: float = 0.7, top_k: int = 40, top_p: float = 0.9,
                 eos_token_id: int = 2) -> torch.Tensor:
        """Autoregressive generation with top-k + top-p sampling."""
        self.eval()
        for _ in range(max_tokens):
            logits = self(input_ids[:, -self.config.max_seq_len:])
            nxt = logits[:, -1, :] / max(temperature, 1e-5)

            if 0 < top_k < nxt.size(-1):
                v, _ = torch.topk(nxt, top_k)
                nxt = torch.where(nxt < v[:, -1].unsqueeze(-1),
                                 torch.full_like(nxt, -float('inf')), nxt)

            if top_p < 1.0:
                sl, si = torch.sort(nxt, descending=True)
                cum = torch.cumsum(F.softmax(sl, dim=-1), dim=-1)
                rem = cum > top_p
                rem[..., 1:] = rem[..., :-1].clone()
                rem[..., 0] = False
                nxt = nxt.masked_fill(rem.scatter(1, si, rem), -float('inf'))

            pr = F.softmax(nxt, dim=-1)
            if torch.isnan(pr).any() or (pr < 0).any():
                pr = torch.ones_like(pr) / pr.size(-1)

            tok = torch.multinomial(pr, num_samples=1)
            input_ids = torch.cat([input_ids, tok], dim=1)
            if tok.item() == eos_token_id:
                break

        return input_ids


# ─── Dataset ────────────────────────────────────────────────────

class TextDataset(Dataset):
    """Tokenizes texts into fixed-length chunks with sliding window."""

    def __init__(self, texts: List[str], tokenizer: NoahTokenizer, max_length: int = 256):
        self.data = []
        stride = max(max_length // 2, 1)
        for text in texts:
            tokens = tokenizer.encode(text)
            for i in range(0, len(tokens) - max_length, stride):
                chunk = tokens[i:i + max_length]
                if len(chunk) == max_length:
                    self.data.append(chunk)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        t = self.data[idx]
        return torch.tensor(t[:-1], dtype=torch.long), torch.tensor(t[1:], dtype=torch.long)


__all__ = ["NoahConfig", "NoahLLM", "NoahTokenizer", "NOAH_CONFIGS", "TextDataset", "sanitize_text"]
