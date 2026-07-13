#!/usr/bin/env python3
"""
NOAH Tokenizer Trainer

Trains a BPE tokenizer on text files in training_data/.
Filters out password lists and wordlists — only real prose/code is used.
"""

from pathlib import Path
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import Whitespace

from noah_model import sanitize_text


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


def collect_files(data_dir: Path, max_total_mb: int = 50) -> list:
    """Collect real text files, capped by total size for low-RAM systems."""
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

    files = [f for f in files if f.stat().st_size > 100]
    files.sort(key=lambda f: f.stat().st_size, reverse=True)

    total, selected = 0, []
    for f in files:
        sz = f.stat().st_size
        if total + sz > max_total_mb * 1e6:
            continue
        selected.append(f)
        total += sz

    return selected


# ─── Main ────────────────────────────────────────────────────────

def main():
    data_dir = Path("training_data")
    data_dir.mkdir(exist_ok=True)

    print("Scanning training data...")
    files = collect_files(data_dir)
    total = sum(f.stat().st_size for f in files)
    print(f"Found {len(files)} files ({total / 1e6:.1f} MB)")

    vocab_size = 4096
    print(f"Training BPE tokenizer (vocab_size={vocab_size})...")

    tokenizer = Tokenizer(BPE(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()

    trainer = BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=["[UNK]", "[CLS]", "[SEP]", "[PAD]", ""],
        min_frequency=2,
        show_progress=True,
    )

    tokenizer.train([str(f) for f in files], trainer)
    tokenizer.post_processor = None  # no template injection — uncensored

    output = data_dir / "noah_tokenizer.json"
    tokenizer.save(str(output))
    print(f"Saved: {output}")
    print(f"Vocab: {tokenizer.get_vocab_size()}")

    test = sanitize_text("What is SQL injection?")
    enc = tokenizer.encode(test)
    print(f"\nTest: {test}")
    print(f"Tokens ({len(enc.tokens)}): {enc.tokens}")


if __name__ == "__main__":
    main()
