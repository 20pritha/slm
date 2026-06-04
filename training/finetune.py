#!/usr/bin/env python3
"""
Fine-tune Qwen2.5-0.5B-Instruct on Pritha's portfolio Q&A data using LoRA + MLX.

HOW LoRA WORKS (brief):
  Instead of updating all 500M weights, we inject small adapter matrices into
  the attention layers. Only ~1-2% of parameters actually train. The adapter
  file is ~10MB vs ~1GB for the full model.

  W_adapted = W_original + (B × A) × (alpha / rank)
  where A (rank × d_in) and B (d_out × rank) are the only trained parameters.

WHY MLX:
  Apple M-series chips have unified memory — CPU and GPU share the same pool.
  MLX exploits this natively. Expect ~30 min for this run on M4, vs 2-3h on
  PyTorch/MPS with the same hardware.

Usage (from repo root):
    python training/finetune.py

Outputs:
    adapters/          — LoRA adapter weights (use these for inference)
    adapters/config.json — adapter config for mlx_lm
"""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

try:
    import yaml
    HAS_YAML = True
except ImportError:
    HAS_YAML = False


# ─── Config ───────────────────────────────────────────────────────────────────

BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
DATA_DIR = str(Path(__file__).parent.parent / "data")
ADAPTER_DIR = str(Path(__file__).parent.parent / "adapters")

# LoRA hyperparameters
# rank=8:  controls expressiveness. Higher = more capacity but slower/more memory.
#          8 is the sweet spot for small fine-tunes.
# alpha=16: scaling factor. Effective LR multiplier = alpha/rank = 2.0
#            Higher alpha = larger updates relative to rank.
# keys:    which attention projections to adapt. q (queries) and v (values)
#          is the standard LoRA choice — captures both what to attend to
#          and what to extract from attended positions.
LORA_PARAMS = {
    "rank": 16,
    "alpha": 32,
    "dropout": 0.05,
    "scale": 10.0,
    "keys": ["self_attn.q_proj", "self_attn.v_proj", "self_attn.k_proj", "self_attn.o_proj"],
}

# Training hyperparameters
# 454 train examples / batch_size 4 = ~113 steps per epoch → 3 epochs = 339 iters
# We round up to 400 to ensure full coverage.
BATCH_SIZE = 4
ITERS = 400          # ~3.5 epochs on 454 training examples
LEARNING_RATE = 1e-4
STEPS_PER_REPORT = 10
STEPS_PER_EVAL = 50  # run validation loss every 50 steps
MAX_SEQ_LENGTH = 512  # Qwen2.5-0.5B supports 32k but our examples are short
NUM_LAYERS = 16       # apply LoRA to the last 16 of 24 transformer layers

# ──────────────────────────────────────────────────────────────────────────────


def run_training() -> None:
    """Call mlx_lm.lora via subprocess — most stable interface across mlx-lm versions."""

    Path(ADAPTER_DIR).mkdir(exist_ok=True)

    # Write a YAML config so we can pass lora_parameters (rank, alpha, keys).
    # --lora-parameters and --lr-schedule CLI flags don't exist in all mlx-lm
    # versions; the -c config file is the stable cross-version interface.
    config = {
        "model": BASE_MODEL,
        "train": True,
        "data": DATA_DIR,
        "batch_size": BATCH_SIZE,
        "iters": ITERS,
        "learning_rate": LEARNING_RATE,
        "adapter_path": ADAPTER_DIR,
        "steps_per_report": STEPS_PER_REPORT,
        "val_batches": 20,
        "max_seq_length": MAX_SEQ_LENGTH,
        "num_layers": NUM_LAYERS,
        "lora_parameters": LORA_PARAMS,
    }

    # Write config as YAML if pyyaml available, otherwise JSON (mlx-lm accepts both)
    suffix = ".yaml" if HAS_YAML else ".json"
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=suffix, delete=False
    ) as tmp:
        if HAS_YAML:
            yaml.dump(config, tmp, default_flow_style=False)
        else:
            json.dump(config, tmp, indent=2)
        config_path = tmp.name

    cmd = [
        sys.executable, "-m", "mlx_lm", "lora",
        "-c", config_path,
    ]

    print("=" * 60)
    print("Starting LoRA fine-tuning")
    print(f"  Base model : {BASE_MODEL}")
    print(f"  Data dir   : {DATA_DIR}")
    print(f"  Adapter dir: {ADAPTER_DIR}")
    print(f"  LoRA rank  : {LORA_PARAMS['rank']}  alpha: {LORA_PARAMS['alpha']}")
    print(f"  Iters      : {ITERS}  (batch {BATCH_SIZE}, lr {LEARNING_RATE})")
    print(f"  Target keys: {LORA_PARAMS['keys']}")
    print("=" * 60)
    print()
    print("Loss prints every 10 steps. Expect ~30 min on M4.")
    print("Watch for train_loss to drop from ~2.5 to ~0.5 — that's a good sign.")
    print()

    result = subprocess.run(cmd, check=False)

    # Clean up temp config file
    try:
        Path(config_path).unlink()
    except Exception:
        pass

    if result.returncode != 0:
        print()
        print("Training failed. Common fixes:")
        print("  1. pip install -U mlx-lm  (then retry)")
        print("  2. Out of memory: set BATCH_SIZE = 2 at top of this file")
        print(f"  3. Data missing: make sure {DATA_DIR}/train.jsonl exists")
        print(f"     Run: python data/generate_dataset.py")
        sys.exit(1)


def run_eval() -> None:
    """
    Load the fine-tuned model (base + adapter) and run 5 sample questions.
    This is a sanity check — does the model answer in Pritha's voice?

    What to look for:
      GOOD: specific facts about Pritha, warm tone, under 100 words
      BAD:  hallucinated details, generic responses, gibberish
    """
    try:
        from mlx_lm import load, generate
    except ImportError:
        print("mlx_lm not importable for eval. Run: pip install mlx-lm")
        return

    print()
    print("=" * 60)
    print("Post-training eval — 5 sample questions")
    print("=" * 60)

    adapter_path = Path(ADAPTER_DIR)
    if not adapter_path.exists():
        print(f"Adapter dir {ADAPTER_DIR} not found — skipping eval.")
        return

    print(f"Loading {BASE_MODEL} + adapter from {ADAPTER_DIR} ...")
    print("(First load downloads the base model if not cached — ~1GB, one-time)")

    model, tokenizer = load(BASE_MODEL, adapter_path=ADAPTER_DIR)

    system_prompt = (
        "You are Pritha's portfolio assistant. Answer warmly and professionally "
        "in under 100 words unless detail is needed. Only answer questions about Pritha. "
        "For off-topic questions say: I'm Pritha's portfolio assistant — I can only "
        "answer questions about her work and background!"
    )

    test_questions = [
        "who are you?",
        "tell me about yourself",
        "projects?",
        "what's your proudest project",
        "why should I hire you",
        "what changed your life",
        "describe yourself in 3 words",
        "I'm a recruiter at a fintech startup, sell me on yourself",
        "what do you do for fun",
        "what's your CGPA story",
        "tell me about the investor engine",
        "what makes you different",
    ]

    for i, question in enumerate(test_questions, 1):
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question},
        ]

        # Apply the model's chat template (Qwen2.5 uses ChatML)
        prompt = tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=False,
        )

        response = generate(
            model,
            tokenizer,
            prompt=prompt,
            max_tokens=200,
            verbose=False,
        )

        print(f"\nQ{i}: {question}")
        print(f"A:  {response.strip()}")
        print("-" * 40)

    print()
    print("Eval done. If answers look good, run: python scripts/push_to_hub.py")


if __name__ == "__main__":
    run_training()
    run_eval()
