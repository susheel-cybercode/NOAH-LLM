#!/usr/bin/env python3
"""
NOAH Training Script

Memory-efficient training for low-spec systems.
Features: cosine LR + warmup, gradient accumulation, mixed precision,
validation split, perplexity tracking, best-model checkpointing, resume.

Usage:
    python noah_train.py --size tiny --epochs 10
    python noah_train.py --size small --epochs 3 --batch-size 8 --device cuda
    python noah_train.py --resume noah_tiny.pt --epochs 20
"""

import argparse
import math
import os
from pathlib import Path
from typing import List

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from noah_model import NoahLLM, NoahConfig, NOAH_CONFIGS, NoahTokenizer


# ─── LR Schedule ────────────────────────────────────────────────

def cosine_lr(step, max_steps, warmup, max_lr, min_lr):
    if step < warmup:
        return max_lr * (step + 1) / max(warmup, 1)
    if step >= max_steps:
        return min_lr
    t = (step - warmup) / max(max_steps - warmup, 1)
    return min_lr + 0.5 * (max_lr - min_lr) * (1 + math.cos(math.pi * t))


# ─── Evaluation ──────────────────────────────────────────────────

@torch.no_grad()
def evaluate(model, loader, criterion, device, vocab_size):
    model.eval()
    total, n = 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        loss = criterion(model(x).view(-1, vocab_size), y.view(-1))
        total += loss.item()
        n += 1
        if n >= 30:
            break
    model.train()
    return total / max(n, 1)


# ─── File Collection ─────────────────────────────────────────────

INCLUDE_PATTERNS = {
    "coding.txt", "gutenberg_sherlock.txt", "gutenberg_alice.txt",
    "gutenberg_dracula.txt", "gutenberg_frankenstein.txt", "gutenberg_jekyll.txt",
    "gutenberg_combined.txt", "tech_rfc791_ip.txt", "tech_rfc793_tcp.txt",
    "tech_rfc2616_http.txt", "tech_rfc5246_tls.txt", "tech_rfc8446_tls13.txt",
    "tech_owasp_top10.txt", "tech_mitre_attack.txt", "tech_python_pep8.txt",
    "tech_python_pep257.txt", "tech_combined.txt", "noah_persona.txt",
    "noah_qa_pairs.txt", "cybersec_fundamentals.txt",
    "coding_python_guide.txt", "networking_protocols.txt",
}
INCLUDE_DIRS = {"coding", "books", "arxiv", "psychology", "computer_vision"}


def collect_files(data_dir: Path) -> list:
    files = []
    for f in data_dir.glob("*.txt"):
        if f.name in INCLUDE_PATTERNS:
            files.append(f)
    for f in data_dir.glob("book_*.txt"):
        if f not in files:
            files.append(f)
    for subdir in data_dir.iterdir():
        if subdir.is_dir() and subdir.name in INCLUDE_DIRS:
            for f in subdir.rglob("*.txt"):
                if 100 < f.stat().st_size < 5_000_000:
                    files.append(f)
    return [f for f in files if f.stat().st_size > 100]


# ─── Training ────────────────────────────────────────────────────

def train(model_size="tiny", data_dir="training_data", epochs=10,
          batch_size=2, learning_rate=1.5e-4, device="auto", resume=None,
          val_split=0.05, warmup_ratio=0.05, min_lr_ratio=0.1, grad_accum=4):

    config = NOAH_CONFIGS[model_size]
    print(f"\n{'='*55}")
    print(f"  NOAH-{model_size.upper()} | {config.params_count:,} params")
    print(f"  Epochs: {epochs} | Batch: {batch_size} | Accum: {grad_accum}")
    print(f"  Effective batch: {batch_size * grad_accum}")
    print(f"{'='*55}\n")

    dev = torch.device("cuda" if device == "auto" and torch.cuda.is_available()
                       else device if device != "auto" else "cpu")
    print(f"Device: {dev}")

    # Tokenizer
    tok_path = Path(data_dir) / "noah_tokenizer.json"
    if not tok_path.exists():
        print("ERROR: No tokenizer. Run: python noah_tokenizer.py")
        return

    tok = NoahTokenizer(str(tok_path))
    cfg = NoahConfig(**{**config.__dict__, "vocab_size": tok.vocab_size})
    print(f"Vocab: {tok.vocab_size}")

    # Collect and tokenize files
    files = collect_files(Path(data_dir))
    print(f"Files: {len(files)}")

    max_len = min(cfg.max_seq_len, 256)
    chunks = []
    for i, fp in enumerate(files):
        try:
            tokens = tok.encode(NoahTokenizer.sanitize_text(
                fp.read_text(encoding="utf-8", errors="ignore")))
            stride = max(max_len // 2, 1)
            for j in range(0, len(tokens) - max_len, stride):
                c = tokens[j:j + max_len]
                if len(c) == max_len:
                    chunks.append(c)
        except Exception:
            pass
        if (i + 1) % 50 == 0:
            print(f"  {i+1}/{len(files)} files → {len(chunks)} chunks")

    print(f"Total chunks: {len(chunks)}")
    if not chunks:
        print("No data!")
        return

    # Train/val split
    import random
    random.shuffle(chunks)
    vs = max(1, int(len(chunks) * val_split))
    train_c, val_c = chunks[:-vs], chunks[-vs:]
    print(f"Train: {len(train_c)} | Val: {vs}")

    class DS(torch.utils.data.Dataset):
        def __init__(s, c): s.c = c
        def __len__(s): return len(s.c)
        def __getitem__(s, i):
            t = s.c[i]
            return torch.tensor(t[:-1], dtype=torch.long), torch.tensor(t[1:], dtype=torch.long)

    train_loader = DataLoader(DS(train_c), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(DS(val_c), batch_size=batch_size)
    del chunks

    # Model
    model = NoahLLM(cfg).to(dev)
    print(f"Params: {sum(p.numel() for p in model.parameters()):,}")

    start_ep, step, best_val = 0, 0, float("inf")
    if resume and os.path.exists(resume):
        import noah_model as nm
        torch.serialization.add_safe_globals([nm.NoahConfig])
        ck = torch.load(resume, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model_state_dict"])
        start_ep = ck.get("epoch", 0)
        step = ck.get("global_step", 0)
        best_val = ck.get("best_val_loss", float("inf"))
        print(f"Resumed: epoch {start_ep}, step {step}, best {best_val:.4f}")

    # Optimizer with separate weight decay groups
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        (no_decay if p.dim() < 2 or "norm" in n.lower() or "embed" in n.lower() else decay).append(p)
    opt = torch.optim.AdamW([
        {"params": decay, "weight_decay": 0.1},
        {"params": no_decay, "weight_decay": 0.0},
    ], lr=learning_rate, betas=(0.9, 0.95))

    crit = nn.CrossEntropyLoss(ignore_index=tok.pad_token_id)

    total_steps = epochs * len(train_loader) // grad_accum
    warmup = int(total_steps * warmup_ratio)
    min_lr = learning_rate * min_lr_ratio
    use_amp = dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    print(f"Steps: {total_steps} | Warmup: {warmup} | Min LR: {min_lr:.2e}\n")

    save = f"noah_{model_size}.pt"
    best = f"noah_{model_size}_best.pt"

    # ─── Train loop ──────────────────────────────────────────
    model.train()
    for ep in range(start_ep, epochs):
        ep_loss, acc_loss = 0.0, 0.0
        opt.zero_grad()

        for bi, (x, y) in enumerate(train_loader):
            x, y = x.to(dev), y.to(dev)

            with torch.amp.autocast("cuda", enabled=use_amp):
                loss = crit(model(x).view(-1, tok.vocab_size), y.view(-1)) / grad_accum

            scaler.scale(loss).backward()
            acc_loss += loss.item() * grad_accum

            if (bi + 1) % grad_accum == 0:
                lr = cosine_lr(step, total_steps, warmup, learning_rate, min_lr)
                for g in opt.param_groups:
                    g["lr"] = lr
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad()
                step += 1
                ep_loss += acc_loss
                if step % 20 == 0:
                    print(f"  Ep {ep+1}/{epochs} | Step {step}/{total_steps} | "
                          f"Loss {acc_loss/grad_accum:.4f} | LR {lr:.2e}")
                acc_loss = 0.0

        tr = ep_loss / max(len(train_loader) // grad_accum, 1)
        vl = evaluate(model, val_loader, crit, dev, tok.vocab_size)
        ppl = math.exp(min(vl, 20))
        print(f"\n  Ep {ep+1} done | Train {tr:.4f} | Val {vl:.4f} | PPL {ppl:.2f}\n")

        ckpt = {"model_state_dict": model.state_dict(), "config": cfg,
                "vocab_size": tok.vocab_size, "model_size": model_size,
                "epoch": ep + 1, "global_step": step, "best_val_loss": best_val}
        torch.save(ckpt, save)

        if vl < best_val:
            best_val = vl
            ckpt["best_val_loss"] = best_val
            torch.save(ckpt, best)
            print(f"  ★ New best: {vl:.4f} → {best}")

    print(f"\nDone! Best val loss: {best_val:.4f}")
    return model


def main():
    p = argparse.ArgumentParser(description="NOAH Training")
    p.add_argument("--size", choices=["tiny", "small", "medium", "large"], default="tiny")
    p.add_argument("--data", default="training_data")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--lr", type=float, default=1.5e-4)
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--resume", default=None)
    p.add_argument("--val-split", type=float, default=0.05)
    p.add_argument("--grad-accum", type=int, default=4)
    args = p.parse_args()

    train(model_size=args.size, data_dir=args.data, epochs=args.epochs,
          batch_size=args.batch_size, learning_rate=args.lr, device=args.device,
          resume=args.resume, val_split=args.val_split, grad_accum=args.grad_accum)


if __name__ == "__main__":
    main()
