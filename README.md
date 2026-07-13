# NOAH LLM

<p align="center">
  <strong>A fully uncensored, from-scratch personal transformer LLM.</strong><br>
  No API keys. No cloud. No censorship. Your machine, your model, your rules.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.10+-blue" alt="Python">
  <img src="https://img.shields.io/badge/pytorch-2.1+-red" alt="PyTorch">
  <img src="https://img.shields.io/badge/license-MIT-green" alt="License">
  <img src="https://img.shields.io/badge/uncensored-yes-orange" alt="Uncensored">
</p>

---

## Why NOAH?

| Feature | NOAH | Commercial LLMs |
|---------|------|----------------|
| Runs locally | Yes | No |
| No API keys | Yes | No |
| Uncensored | Yes | No |
| Train on your data | Yes | No |
| Free | Yes | No |
| Private | Yes | No |

NOAH is a decoder-only transformer language model built from scratch in Python. It learns from whatever text you give it — books, code, cybersecurity docs, psychology papers, conversation logs. Drop `.txt` files in a folder, run one command, and it learns.

## Quick Start

```bash
git clone https://github.com/susheel-cybercode/NOAH-LLM.git
cd NOAH-LLM
pip install -r requirements.txt

# 1. Train tokenizer
python noah_tokenizer.py

# 2. Train model (CPU: ~2 hours for tiny)
python noah_train.py --size tiny --epochs 10

# 3. Chat with your model
python noah_chat.py --size tiny

# 4. Or serve as API
./start.sh
```

## Model Sizes

| Size | Params | Layers | Dim | Vocab | Context | RAM (Train) | RAM (Infer) |
|------|--------|--------|-----|-------|---------|-------------|-------------|
| **Tiny** | 1.1M | 3 | 128 | 4096 | 256 | ~1 GB | ~50 MB |
| **Small** | 4M | 4 | 256 | 4096 | 512 | ~2 GB | ~100 MB |
| **Medium** | 25M | 8 | 512 | 8192 | 1024 | ~4 GB | ~300 MB |
| **Large** | 85M | 12 | 768 | 8192 | 2048 | ~8 GB | ~500 MB |

## Training

### Low-spec machine (4 cores, 8GB RAM, no GPU)
```bash
python noah_train.py --size tiny --epochs 10 --batch-size 2 --grad-accum 4
```

### With GPU
```bash
python noah_train.py --size small --epochs 5 --batch-size 8 --device cuda
```

### Resume from checkpoint
```bash
python noah_train.py --size tiny --resume noah_tiny.pt --epochs 20
```

### Training Features
- **Cosine LR schedule** with linear warmup
- **Gradient accumulation** for effective batch > memory
- **Mixed precision** (bf16) on CUDA
- **Validation split** with perplexity tracking
- **Best-model checkpointing** — saves to `noah_<size>_best.pt`
- **Resume** from any checkpoint
- **Weight decay separation** — bias and LayerNorm excluded

## Teaching NOAH

Drop any `.txt` files into `training_data/`:

```
training_data/
├── noah_persona.txt          # Uncensored persona definition
├── noah_qa_pairs.txt         # Q&A conversation examples
├── cybersec_fundamentals.txt # Cybersecurity tutorials
├── coding_python_guide.txt   # Python programming guide
├── networking_protocols.txt  # TCP, UDP, HTTP, TLS, DNS
├── book_*.txt                # Public domain books
└── your_files.txt            # Add anything you want
```

Then retrain:
```bash
python noah_tokenizer.py && python noah_train.py --size tiny --epochs 10
```

NOAH will learn from whatever you give it. More data = smarter model.

## API Server

```bash
./start.sh
# or
python noah_api.py --model-size tiny --port 8000
```

### Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | Health check |
| GET | `/v1/models` | List available models |
| POST | `/v1/chat/completions` | Chat (OpenAI-compatible) |

### Example

```bash
# Health check
curl http://localhost:8000/health
# → {"status":"ok","model":"NOAH","device":"cpu"}

# Chat
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [{"role": "user", "content": "Explain SQL injection"}],
    "max_tokens": 256
  }'
```

## Apple of Eden Integration

```bash
# Terminal 1: Start NOAH
./start.sh

# Terminal 2: Configure Eden
cd ~/Desktop/theappleofeden
export AI_PROVIDER=custom_local
export CUSTOM_LLM_URL=http://localhost:8000
export CUSTOM_MODEL=noah

# Terminal 3: Run Eden
python eden_core.py --chat
```

## Architecture

```
Input Tokens
    │
    ▼
┌──────────────────┐
│ Token Embedding   │  ← Weight-tied with output
│ + Position Embed  │
└────────┬─────────┘
         │
    ┌────▼────┐
    │ Block 1 │ ← Pre-norm Transformer
    └────┬────┘   • Multi-head causal attention
    ┌────▼────┐   • GELU feed-forward
    │ Block 2 │   • LayerNorm + residual
    └────┬────┘
    ┌────▼────┐
    │ Block N │
    └────┬────┘
         │
    ┌────▼────┐
    │ LayerNorm│
    └────┬────┘
         │
    ┌────▼────┐
    │ Linear  │ → Logits → Top-k/Top-p → Next Token
    └─────────┘
```

## Project Structure

```
NOAH-LLM/
├── noah_model.py      # Transformer architecture + tokenizer
├── noah_tokenizer.py   # BPE tokenizer trainer
├── noah_train.py       # Training script (LR schedule, validation, checkpoints)
├── noah_chat.py        # Interactive chat
├── noah_api.py         # OpenAI-compatible API server
├── start.sh            # One-command launcher with health check
├── requirements.txt    # Dependencies
├── LICENSE             # MIT
└── training_data/      # Drop your .txt files here
    ├── noah_persona.txt
    ├── noah_qa_pairs.txt
    ├── cybersec_fundamentals.txt
    ├── coding_python_guide.txt
    ├── networking_protocols.txt
    └── book_*.txt
```

## License

MIT — Your machine, your model, your rules.
