"""Fetch a pinned Apache-2.0 encoder without executing remote code."""
import argparse
from pathlib import Path
from scripts.prepare_dataset import download

BASE = Path(__file__).resolve().parents[1]
MODELS = {
    # 6 layers, 384 hidden units. The deployed model is fine-tuned from this encoder.
    "minilm": {"id": "sentence-transformers/all-MiniLM-L6-v2", "revision": "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
               "files": ["config.json", "vocab.txt", "tokenizer.json", "tokenizer_config.json",
                         "special_tokens_map.json", "model.safetensors", "README.md"]},
    # 2 layers, 128 hidden units. Used by the earlier experiments B and E1-E4.
    "bert-tiny": {"id": "google/bert_uncased_L-2_H-128_A-2", "revision": "30b0a37ccaaa32f332884b96992754e246e48c5f",
                  "files": ["config.json", "vocab.txt", "model.safetensors", "README.md"]},
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", choices=sorted(MODELS), default="minilm")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    model = MODELS[args.name]
    output = args.output or BASE / ".cache" / args.name
    for name in model["files"]:
        download(f"https://huggingface.co/{model['id']}/resolve/{model['revision']}/{name}", output / name)
        print(f"Downloaded {name}", flush=True)


if __name__ == "__main__":
    main()
