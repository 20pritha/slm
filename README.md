# portfolio-slm

Fine-tune a small language model on data about yourself, host it free on Hugging Face, and embed it as a chatbot in your portfolio.

**Stack:** Qwen2.5-0.5B-Instruct → LoRA fine-tune (MLX, Apple Silicon native) → HF Inference API → Next.js proxy route → React chat widget

**Why this is impressive to show recruiters:**
You trained a model on your own data, shipped it to a public API, and embedded it in a live product. That's the full ML lifecycle — data → train → serve — in a weekend.

---

## How an SLM works (the 2-minute version)

A *small language model* (SLM) is a pretrained transformer with fewer than ~1B parameters. It already understands language — we're not teaching it English from scratch. We're *steering* it: given 500 examples of (question about Pritha → ideal answer), LoRA nudges the model's attention weights so it answers in this persona rather than generic chat mode.

**LoRA (Low-Rank Adaptation):** Instead of updating all 500M weights (slow, expensive), we inject small matrices into the attention layers. Only ~1–2% of parameters actually train. Result: a ~10MB adapter file you merge back into the base model for deployment.

**MLX:** Apple's native ML framework. On M-series chips, CPU and GPU share the same memory pool. MLX exploits this — fine-tuning that takes 2-3h on PyTorch/MPS takes ~30 min with MLX on M4.

---

## Prerequisites

- MacBook with Apple M1/M2/M3/M4 chip (24GB unified memory recommended)
- Python 3.11+
- Hugging Face account — create free at huggingface.co
- HF write token — generate at huggingface.co/settings/tokens

---

## Step 1 — Install dependencies

```bash
cd portfolio-slm
pip install -r requirements.txt
```

Note: `mlx` and `mlx-lm` only install on Apple Silicon. On x86 Macs or Linux, replace with `pip install transformers peft accelerate` and adapt `finetune.py` to use the PEFT LoRA trainer instead.

---

## Step 2 — Generate the training dataset

```bash
python data/generate_dataset.py
```

This writes `data/train.jsonl` (454 examples) and `data/valid.jsonl` (51 examples).

Each line is a ChatML-formatted Q&A pair:
```json
{"messages": [
  {"role": "system", "content": "You are Pritha's portfolio assistant..."},
  {"role": "user", "content": "Who is Pritha Mishra?"},
  {"role": "assistant", "content": "Pritha Mishra is a final-year B.Tech student..."}
]}
```

**To update info:** edit the `QA_PAIRS` list in `data/generate_dataset.py` and re-run. See the "How to update" section below.

---

## Step 3 — Fine-tune the model

```bash
python training/finetune.py
```

What happens:
1. Downloads Qwen2.5-0.5B-Instruct from HF Hub (~1GB, cached after first download)
2. Applies LoRA to `q_proj` and `v_proj` attention layers (rank 8, alpha 16)
3. Trains for ~400 steps (~3.5 epochs) on your 454 training examples
4. Prints loss every 10 steps — watch it drop from ~2.5 to ~0.5
5. Saves adapter weights to `adapters/`
6. Runs 5 sample questions so you can sanity-check quality

**Expected time on M4:** ~25–35 minutes

**Loss interpretation:**
- 2.0–2.5 at step 10 → normal start
- 1.0–1.5 at step 200 → learning well
- 0.3–0.7 at step 400 → good convergence
- Below 0.3 → overfitting (rare with 500 examples)

**If training fails:**
```bash
# Wrong mlx-lm version (try removing --lr-schedule flag):
pip install -U mlx-lm

# Out of memory (reduce batch size):
# Edit BATCH_SIZE = 2 in training/finetune.py
```

---

## Step 4 — Push to Hugging Face Hub

```bash
# Login once:
huggingface-cli login
# Paste your HF write token when prompted

# Push (replace with your username):
python scripts/push_to_hub.py --username YOUR_HF_USERNAME
```

This merges the LoRA adapter into the base model and uploads the full model (~1GB) to `huggingface.co/YOUR_USERNAME/pritha-portfolio-slm`.

The merge step is necessary because the HF Inference API serves the model directly — it doesn't know about separate adapters.

**After push completes**, the script prints:
```
Model page : https://huggingface.co/YOUR_USERNAME/pritha-portfolio-slm
Inference  : https://api-inference.huggingface.co/models/YOUR_USERNAME/pritha-portfolio-slm
HF_MODEL_ID = YOUR_USERNAME/pritha-portfolio-slm
```

---

## Step 5 — Add environment variables to Vercel

In your Vercel dashboard → project → Settings → Environment Variables, add:

| Variable | Value |
|---|---|
| `HF_MODEL_ID` | `YOUR_USERNAME/pritha-portfolio-slm` |
| `HF_API_TOKEN` | your HF **read** token (from huggingface.co/settings/tokens) |

The `HF_API_TOKEN` is a server-side secret — it lives in Vercel and is never shipped to the browser. The Next.js route handler reads it on the server.

Redeploy after adding variables.

---

## Step 6 — Add the floating chat widget (optional)

To add a persistent floating chat bubble (bottom-right corner) to your portfolio, add `<ChatBot floating />` to your root layout:

```tsx
// app/layout.tsx
import ChatBot from '@/components/ChatBot'

export default function RootLayout({ children }) {
  return (
    <html>
      <body>
        {children}
        <ChatBot floating />
      </body>
    </html>
  )
}
```

The existing embedded ChatBot (used in your sidebar/hero) is unchanged — the `floating` prop opts into the overlay mode.

---

## Cold start behaviour

HF free tier spins models down after ~15 minutes of inactivity. When someone hits a cold model:

1. HF returns `503 {"error": "Model ... is currently loading"}`
2. The Next.js route retries up to 3 times with 5-second delays
3. If still loading after 3 retries, the ChatBot shows an amber "Model warming up (~20s)" banner
4. The user retries manually and the model is warm

Warm models respond in 1–3 seconds. Cold start takes ~20–40 seconds for a 0.5B model on HF free tier. This is a known tradeoff of free hosting.

---

## Fallback behaviour

The route checks for `HF_MODEL_ID` and `HF_API_TOKEN` first. If neither is set, it falls back to Groq (`GROQ_API_KEY`). This means your chatbot keeps working while the model is being trained — no downtime during the transition.

---

## How to update your info

When your details change (new job, new project, new skill), edit `data/generate_dataset.py`:

1. Find the relevant section (sections are labelled with comments like `# ===== PROJECTS =====`)
2. Update the `answer` string in the relevant tuple
3. Add new `(variants, answer)` tuples for new topics
4. Re-run: `python data/generate_dataset.py`
5. Re-run: `python training/finetune.py` (will overwrite `adapters/`)
6. Re-run: `python scripts/push_to_hub.py --username YOUR_USERNAME`
7. Redeploy Vercel (or it auto-deploys if connected to GitHub)

Fine-tuning again takes ~30 min. You can also just update the `SYSTEM_PROMPT` in `app/api/chat/route.ts` for quick fact updates without retraining — the base model (with or without adapter) still follows the system prompt.

---

## Repository structure

```
portfolio-slm/
├── data/
│   ├── generate_dataset.py   # generates train.jsonl + valid.jsonl
│   ├── train.jsonl           # 454 ChatML training examples
│   └── valid.jsonl           # 51 validation examples
├── training/
│   └── finetune.py           # MLX LoRA fine-tuning (calls mlx_lm.lora)
├── scripts/
│   └── push_to_hub.py        # merges adapter + uploads to HF Hub
├── requirements.txt
└── README.md
```

**Portfolio repo additions:**
- `app/api/chat/route.ts` — server-side proxy to HF Inference API (with retry, 429, cold-start handling)
- `components/ChatBot.tsx` — updated with `floating` prop and warming-up indicator

---

## Rate limits (HF free tier)

The free Inference API allows ~30,000 requests/month per token. For a portfolio site with normal traffic this is more than enough. The route handles `429` gracefully with a user-friendly message.

If you expect high traffic, consider: upgrading to HF Pro ($9/mo), or using the Groq fallback as primary (it has a generous free tier for Llama).
