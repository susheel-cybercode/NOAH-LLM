#!/usr/bin/env python3
"""
NOAH Chat Interface - Interactive chat with trained NOAH model.
"""

import argparse
import os
import sys
from pathlib import Path

import torch

from noah_model import NoahLLM, NoahConfig, NOAH_CONFIGS, NoahTokenizer


def chat_with_noah(model_size: str = "tiny", device: str = "auto"):
    """Interactive chat with NOAH."""

    config = NOAH_CONFIGS[model_size]

    if device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)

    tokenizer_path = Path("training_data") / "noah_tokenizer.json"
    if not tokenizer_path.exists():
        print("ERROR: Tokenizer not found. Run: python noah_tokenizer.py")
        return

    tokenizer = NoahTokenizer(str(tokenizer_path))
    config = NoahConfig(**{**config.__dict__})
    config.vocab_size = tokenizer.vocab_size

    model = NoahLLM(config).to(device)

    model_path = f"noah_{model_size}.pt"
    if not os.path.exists(model_path):
        best_path = f"noah_{model_size}_best.pt"
        if os.path.exists(best_path):
            model_path = best_path
        else:
            print(f"WARNING: No trained model found ({model_path}). Using random weights.")
            print(f"Train first: python noah_train.py --size {model_size}")

    if os.path.exists(model_path):
        print(f"Loading model from {model_path}...")
        import noah_model
        torch.serialization.add_safe_globals([noah_model.NoahConfig])
        checkpoint = torch.load(model_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        print("Model loaded!")

    max_context = config.max_seq_len - 50

    print("=" * 50)
    print(f"  NOAH LLM - Uncensored Personal AI")
    print(f"  Size: {model_size.upper()} | Device: {device}")
    print(f"  Params: {sum(p.numel() for p in model.parameters()):,}")
    print(f"  Commands: 'exit' | 'clear' | 'save'")
    print("=" * 50)

    conversation_history = []

    while True:
        try:
            prompt = input("\nYou: ").strip()
            if not prompt:
                continue

            if prompt.lower() in ['exit', 'quit', 'q']:
                print("\nNOAH: Goodbye!")
                break

            if prompt.lower() == 'clear':
                conversation_history = []
                print("NOAH: Context cleared.")
                continue

            if prompt.lower() == 'save':
                ts = os.popen("date +%Y%m%d_%H%M%S").read().strip()
                log_path = f"noah_chat_{ts}.txt"
                with open(log_path, "w") as f:
                    for m in conversation_history:
                        f.write(f"{m['role']}: {m['content']}\n\n")
                print(f"NOAH: Saved to {log_path}")
                continue

            conversation_history.append({"role": "user", "content": prompt})

            while len(conversation_history) > 10:
                conversation_history = conversation_history[-10:]

            context_text = "\n".join([f"{m['role']}: {m['content']}" for m in conversation_history])
            context_text += "\nassistant:"

            encoded = [tokenizer.cls_token_id] + tokenizer.encode(
                NoahTokenizer.sanitize_text(context_text)
            )
            if len(encoded) > max_context:
                encoded = encoded[-max_context:]

            input_ids = torch.tensor([encoded], device=device)

            print("\nNOAH: ", end="", flush=True)

            model.eval()
            with torch.no_grad():
                generated = model.generate(
                    input_ids,
                    max_tokens=200,
                    temperature=0.7,
                    top_k=40,
                    top_p=0.9,
                    eos_token_id=tokenizer.sep_token_id,
                    max_context_tokens=max_context,
                )
                response_ids = generated[0][len(input_ids[0]):].tolist()
                response = tokenizer.decode(response_ids).strip()
                print(response, flush=True)

            conversation_history.append({"role": "assistant", "content": response})

        except KeyboardInterrupt:
            print("\n\nNOAH: Interrupted. Goodbye!")
            break
        except Exception as e:
            print(f"\nError: {e}")


def main():
    parser = argparse.ArgumentParser(description="NOAH LLM Chat")
    parser.add_argument("--size", choices=["tiny", "small", "medium", "large"], default="tiny")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    args = parser.parse_args()

    chat_with_noah(args.size, args.device)


if __name__ == "__main__":
    main()
