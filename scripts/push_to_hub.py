#!/usr/bin/env python3
"""
Merge LoRA adapter into the base model and push the full model to Hugging Face Hub.

WHY MERGE FIRST:
  The HF Inference API serves models as-is. It doesn't know about LoRA adapters.
  If you push the adapter alone, the API can't use it. Merging folds the adapter
  weights back into the base model: W_final = W_base + (B × A) × (alpha/rank).
  The merged model is larger (~1GB) but works with any standard inference endpoint.

Prerequisites:
    pip install mlx-lm huggingface_hub
    huggingface-cli login   ← run this once, paste your HF write token

Usage:
    python scripts/push_to_hub.py --username YOUR_HF_USERNAME
    # or set HF_USERNAME env var

The script will push to:
    https://huggingface.co/{username}/pritha-portfolio-slm
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).parent.parent
BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
ADAPTER_DIR = str(REPO_ROOT / "adapters")
MERGED_DIR = str(REPO_ROOT / "merged_model")


def merge_model(username: str) -> str:
    """Use mlx_lm.fuse to merge adapter weights into base model."""
    repo_id = f"{username}/pritha-portfolio-slm"

    print("Step 1 — Merging LoRA adapter into base model ...")
    print(f"  Base  : {BASE_MODEL}")
    print(f"  Adapter: {ADAPTER_DIR}")
    print(f"  Output : {MERGED_DIR}")
    print()

    # mlx_lm.fuse merges LoRA adapter + base model and saves the result
    cmd = [
        sys.executable, "-m", "mlx_lm", "fuse",
        "--model", BASE_MODEL,
        "--adapter-path", ADAPTER_DIR,
        "--save-path", MERGED_DIR,
        "--dequantize",
    ]

    result = subprocess.run(cmd, check=False)
    if result.returncode != 0:
        print("Merge failed. Make sure adapters/ exists and contains adapter_config.json.")
        print("Run training first: python training/finetune.py")
        sys.exit(1)

    print(f"Merge complete. Merged model saved to {MERGED_DIR}")
    return repo_id


def push_to_hub(repo_id: str) -> None:
    """Push merged model and tokenizer to HF Hub using huggingface_hub."""
    try:
        from huggingface_hub import HfApi, create_repo
    except ImportError:
        print("huggingface_hub not installed: pip install huggingface_hub")
        sys.exit(1)

    api = HfApi()
    token = os.environ.get("HF_API_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")

    print()
    print(f"Step 2 — Pushing to Hub: {repo_id}")

    # Create repo if it doesn't exist
    try:
        create_repo(repo_id, repo_type="model", exist_ok=True, token=token)
        print(f"  Repo ready: https://huggingface.co/{repo_id}")
    except Exception as e:
        print(f"  Could not create repo: {e}")
        print("  Make sure you're logged in: huggingface-cli login")
        sys.exit(1)

    # Upload all files from merged_model/
    print("  Uploading model files (this may take a few minutes for ~1GB) ...")
    api.upload_folder(
        folder_path=MERGED_DIR,
        repo_id=repo_id,
        repo_type="model",
        token=token,
        commit_message="Add fine-tuned Pritha portfolio assistant (Qwen2.5-0.5B + LoRA)",
    )

    # Write a minimal model card so HF knows it's a text-generation model
    model_card = f"""---
language: en
license: apache-2.0
base_model: {BASE_MODEL}
tags:
  - portfolio
  - fine-tuned
  - lora
  - qwen2.5
  - text-generation
pipeline_tag: text-generation
---

# Pritha Portfolio Assistant

Fine-tuned {BASE_MODEL} using LoRA (rank 8, alpha 16) on 500+ Q&A pairs
about Pritha Mishra's projects, skills, experience, and background.

## Usage

```python
from transformers import pipeline

pipe = pipeline("text-generation", model="{repo_id}")
prompt = "<|im_start|>system\\nYou are Pritha's portfolio assistant.<|im_end|>\\n<|im_start|>user\\nWho is Pritha?<|im_end|>\\n<|im_start|>assistant\\n"
result = pipe(prompt, max_new_tokens=150, do_sample=True, temperature=0.7)
print(result[0]["generated_text"])
```

## Training details
- Base: {BASE_MODEL}
- Method: LoRA (rank 8, alpha 16, q_proj + v_proj)
- Data: 505 ChatML Q&A pairs about Pritha Mishra
- Framework: MLX + mlx-lm on Apple M4
"""

    api.upload_file(
        path_or_fileobj=model_card.encode(),
        path_in_repo="README.md",
        repo_id=repo_id,
        repo_type="model",
        token=token,
        commit_message="Add model card",
    )

    print()
    print("=" * 60)
    print("Push complete!")
    print()
    print(f"  Model page : https://huggingface.co/{repo_id}")
    print(f"  Inference  : https://api-inference.huggingface.co/models/{repo_id}")
    print()
    print("Add these to your Vercel environment variables:")
    print(f"  HF_MODEL_ID = {repo_id}")
    print(f"  HF_API_TOKEN = <your HF read token from hf.co/settings/tokens>")
    print()
    print("Note: Free tier HF Inference API cold-starts after inactivity.")
    print("Your portfolio route.ts handles this automatically with retry logic.")
    print("=" * 60)


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge LoRA + push to HF Hub")
    parser.add_argument(
        "--username",
        default=os.environ.get("HF_USERNAME", ""),
        help="Your Hugging Face username (or set HF_USERNAME env var)",
    )
    args = parser.parse_args()

    if not args.username:
        print("Error: provide your HF username.")
        print("  python scripts/push_to_hub.py --username YOUR_USERNAME")
        print("  or: export HF_USERNAME=your_username")
        sys.exit(1)

    repo_id = merge_model(args.username)
    push_to_hub(repo_id)


if __name__ == "__main__":
    main()
