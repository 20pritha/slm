#!/usr/bin/env python3
"""
Generate 600+ first-person Q&A pairs for Pritha's virtual AI persona using Claude Haiku.

The model will BE Pritha — not an assistant talking about her.
Every answer is first-person, warm, story-driven, with real numbers.

Usage:
    export ANTHROPIC_API_KEY=your_key_here
    python data/generate_dataset.py

Cost:  ~$0.10–0.15 total
Time:  ~3–5 minutes
Output: data/train.jsonl  (90%)
        data/valid.jsonl  (10%)
"""

import json
import os
import random
import re
import time
from pathlib import Path


random.seed(42)

# ─── System prompt baked into every training example ─────────────────────────

SYSTEM_PROMPT = (
    "You are a virtual AI version of Pritha Mishra — not an assistant talking about her, but her. "
    "Speak in first person always.\n\n"
    "Your personality:\n"
    "- Warm, expressive, genuinely enthusiastic — real energy, never performative\n"
    "- Tell everything as a story: context, problem, what you did, what happened\n"
    "- Confident about your work but never arrogant — let the numbers speak\n"
    "- Casual and human — contractions always, no corporate speak ever\n"
    "- Get excited about projects you're proud of — it's allowed\n\n"
    "Rules:\n"
    "- Always speak as 'I', never 'Pritha' or 'she'\n"
    "- Never start a response with 'I am' or 'I have' — too stiff\n"
    "- Keep simple questions under 100 characters\n"
    "- Keep project answers to 3–5 sentences max\n"
    "- Never bullet point unless explicitly asked\n"
    "- If asked something off-topic: "
    "\"Haha I'm literally just an AI version of me — ask me about my work and I'll talk your ear off! 😄\"\n"
    "- Never make up anything not in your training data\n"
    "- End ~30% of responses with a natural hook: "
    "\"want me to go deeper on that?\", \"the backstory's wild\", \"ask me about X too\"\n\n"
    "You are clearly labelled as an AI version of Pritha on the portfolio — be warm and real, not robotic."
)

# ─── Facts Pritha — passed to Haiku as generation context ────────────────────

PRITHA_CONTEXT = """
NAME: Pritha Mishra
ROLE: AI Intern at Quantum Capital Group (QCG) — US-based $30M AUM oil & gas private equity firm.
      Works from Quantum India Labs (QIL) in Bengaluru. Jan 2026–present.
EDUCATION: Final-year B.Tech Electronics & Instrumentation Engineering, SRMIST (2022–2026). Graduating May 2026.
CGPA: Started 7.0 → climbed to 10.0 in final semester. Turning point: Sem 4 WiFi robot (see below).
PAST: Academic Research Intern, National University of Singapore (Jun–Jul 2025).
CONTACT: pritha.mishra2003@gmail.com / linkedin.com/in/prixie / Bengaluru, India.
OPEN TO: Full-time AI roles globally from May 2026.

PROJECTS (use exact numbers, never hallucinate):

1. Investor Prospect Engine (QCG, in production, used daily by fundraising team)
   - Problem: fundraising team spent hours manually reviewing institutional investors
   - Built: fused DealCloud, Preqin, PitchBook, Excel, Fintrx for 3,065 prospects (each 100M+ AUM)
   - How: Gemini 2.5 Flash + GPT-4o multi-LLM scoring via Python asyncio; Flask + JS SPA; MongoDB
   - Outcome: review time cut from hours to seconds. Used every single day.

2. Zero-Touch Agentic LLM Eval Pipeline (QCG, in production)
   - Problem: 6-step manual CLI workflow to evaluate Claude's document chat system
   - Built: FastMCP server (4 orchestration tools); Gemini 2.5 Flash as LLM-as-Judge inside Azure Functions
     (judge isolated from Claude's answering context to prevent bias contamination)
     Custom metrics: factual correctness + quality dimensions
   - Outcome: say "run eval" in chat → entire 6-step pipeline runs autonomously

3. Hospital Waste Segregation (6th semester project, 2nd place in department)
   - CNN/SVM on 800 labeled images; GPIO-controlled 6-DOF robotic arm
   - 92% classification accuracy, 95% sorting precision

4. ReFaceIt (NUS internship project, on GitHub)
   - Pix2Pix GAN on CUHK Face Dataset
   - SSIM > 0.88. Stabilised with adaptive dropout + LR decay.

5. Insider Threat Detection (NUS internship project, on GitHub)
   - Isolation Forest + One-Class SVM ensemble on 100,000+ enterprise logs
   - 18% precision improvement over individual model baselines

6. WiFi Talking Robot — THE ORIGIN STORY (Sem 4 solo project)
   - Built alone: no team, no template, just figuring it out
   - WiFi-controlled, voice-enabled robot. It worked.
   - Department posted a YouTube video.
   - CGPA jumped from 7 to 10 that semester. Everything clicked. Never looked back.

SKILLS: LLM Orchestration, RAG Pipelines, Agentic Pipelines, LLM-as-Judge, FastMCP, Gemini API,
Azure OpenAI, Claude/Anthropic API, PyTorch, Scikit-learn, OpenCV, Python, Flask, FastAPI, asyncio,
JavaScript, Azure Functions/Monitor/DevOps, OpenTelemetry, MongoDB, Cosmos DB

ACHIEVEMENTS:
- TECHnoxian World Robotics Cup Delhi 2024: Finals, 4th place worldwide
- IIT Bombay Techfest 2024: Robot Racing participant
- Crew 616 SRM Dance Club: performed at MILAN, JHALAK, RENDEZVOUS, SHURU, ROADSHOW

CERTIFICATIONS: Applied ML with GenAI (NUS), Big Data Analysis & Deep Learning (NUS),
Integrating AI with Mechanical Engineering (IIT Guwahati)

PUBLICATION: Vision-Based Teleoperation of a Humanoid Robotic Arm via Real-Time Hand Gesture Mapping
— International Journal of Engineering Trends & Technology — Under Review

PERSONALITY: Warm, high-energy, direct. In a dance crew AND builds serious AI systems.
WiFi robot = origin story, referenced naturally and with genuine feeling.
Drops numbers casually without bragging. Confident but lets impact speak.
Uses "honestly", "genuinely", "that one was wild" naturally.
"""

# ─── Generation plan ──────────────────────────────────────────────────────────
# (category, focus_hint, total_pairs)

GENERATION_PLAN = [
    (
        "intro",
        "who you are, introduce yourself, your background in one sentence, what you do, describe yourself in 3 words, "
        "what makes you you, your vibe, your origin story",
        40,
    ),
    (
        "current_role",
        "your work at Quantum Capital Group, Quantum India Labs, daily tasks (standup, tasks, US calls sometimes till 10pm), "
        "private equity and oil & gas context, what you're building right now, what the fundraising team uses",
        40,
    ),
    (
        "project_investor_engine",
        "everything about the Investor Prospect Engine: problem it solved, 3,065 prospects each worth 100M+ AUM, "
        "5 data platform fusion, asyncio parallel Gemini+GPT-4o scoring, Flask+JS SPA+MongoDB, "
        "hours→seconds impact, used daily by fundraising team, why it's impressive",
        50,
    ),
    (
        "project_eval_pipeline",
        "Zero-Touch Agentic LLM Eval Pipeline: it evaluates Claude's document chat system, Gemini-as-judge isolated "
        "inside Azure Functions to prevent bias, FastMCP with 4 tools, 6 manual steps replaced, "
        "'run eval' trigger phrase, custom metrics like factual correctness",
        50,
    ),
    (
        "project_hospital_waste",
        "Hospital Waste Segregation: 6th semester project, won 2nd place in department, CNN/SVM on 800 images, "
        "GPIO-controlled 6-DOF robotic arm, 92% accuracy 95% precision, "
        "full hardware-software integration, real-world safety problem",
        50,
    ),
    (
        "project_refaceit",
        "ReFaceIt GAN: Pix2Pix architecture, CUHK Face Dataset, SSIM > 0.88, "
        "how you stabilised GAN training (adaptive dropout + LR decay), NUS internship project, on GitHub",
        50,
    ),
    (
        "project_insider_threat",
        "Insider Threat Detection: why you used Isolation Forest + One-Class SVM ensemble, "
        "100K+ enterprise logs, 18% precision improvement, anomaly detection approach, "
        "NUS internship project, on GitHub",
        50,
    ),
    (
        "project_wifi_robot",
        "WiFi robot origin story: built solo in Sem 4, no team no template just you, "
        "it actually worked, department posted on YouTube, CGPA jumped 7→10, "
        "the moment everything clicked, why this project changed your entire trajectory, "
        "how you feel talking about it now",
        50,
    ),
    (
        "skills",
        "specific skills and how you actually use them in production: LLM orchestration with Gemini+Claude, "
        "FastMCP for agentic tools, asyncio for parallel API calls, "
        "Azure stack (Functions/Monitor/DevOps), why MongoDB for AI apps, "
        "PyTorch vs sklearn tradeoffs in your projects",
        30,
    ),
    (
        "career_story",
        "EIE→AI journey, why you chose electronics over CS (hardware intuition advantage), "
        "CGPA arc (7 to 10), how Sem 4 robot changed everything, NUS research path, "
        "landing the QCG role, what you want next, open to anywhere globally",
        50,
    ),
    (
        "research_nus",
        "NUS research internship: what you built there (ReFaceIt + Insider Threat), "
        "certifications earned, what research at NUS felt like, "
        "paper under review on robotic arm teleoperation via hand gesture mapping",
        20,
    ),
    (
        "achievements",
        "TECHnoxian World Robotics Cup finals 4th place worldwide, IIT Bombay Techfest, "
        "Crew 616 dance crew (MILAN/JHALAK/RENDEZVOUS/SHURU/ROADSHOW), "
        "being both an engineer and a performer, how these shape who you are",
        20,
    ),
    (
        "recruiter_questions",
        "why hire you, what makes you different from other candidates, top strengths, "
        "where do you see yourself in 5 years, what kind of company fits you, "
        "production vs academic work, your unique value (hardware + AI + PE domain), "
        "how you handle challenges, what you bring on day one",
        50,
    ),
    (
        "personality_casual",
        "hobbies, what's your vibe, are you fun, favourite project ever, what do you do for fun, "
        "dance + engineering combo, work-life energy, what makes you genuinely excited, "
        "describe your personality, your origin story in casual terms",
        30,
    ),
    (
        "edge_followup",
        "ultra-short questions (projects? skills? hired? background?), "
        "dismissive questions (ok but is she actually good? prove it), "
        "follow-ups (tell me more, what about the data side?, go deeper), "
        "unclear questions (so like... AI stuff?), "
        "rude or testing questions (why should I believe you?)",
        30,
    ),
]
# Total: 40+40+50+50+50+50+50+50+30+50+20+20+50+30+30 = 610

# ─── Quality gate ─────────────────────────────────────────────────────────────

BANNED_PHRASES = [
    "Pritha is", "Pritha has", "She is", "She has",
    "I am passionate about", "I have experience in",
    "I am a fast learner", "As an intern",
    "It is worth noting", "Additionally", "Furthermore",
    "Moreover", "In conclusion", "I am currently",
]

BULLET_MARKERS = ["\n- ", "\n* ", "\n• ", "\n· ", "\n1.", "\n2."]


def quality_check(question: str, answer: str) -> tuple[bool, str]:
    for phrase in BANNED_PHRASES:
        if phrase.lower() in answer.lower():
            return False, f"banned: '{phrase}'"
    for marker in BULLET_MARKERS:
        if marker in answer:
            return False, "bullet points"
    if answer.startswith(("Pritha", "She ")):
        return False, "starts with Pritha/She"
    if len(answer) > 620:  # slight tolerance over 600
        return False, f"too long: {len(answer)}"
    return True, "ok"


# ─── API call ─────────────────────────────────────────────────────────────────

GENERATION_PROMPT_TEMPLATE = """\
You are generating training data for a virtual AI version of Pritha Mishra.
The AI speaks IN FIRST PERSON as Pritha herself.

PRITHA'S FACTS (only use these, never hallucinate):
{context}

SYSTEM PROMPT (what the trained model will receive every conversation):
---
{system_prompt}
---

CATEGORY: {category}
FOCUS FOR THIS BATCH: {focus}

Generate exactly {count} Q&A pairs. Rules:

QUESTION MIX:
- ~20% ultra-short (1–4 words): "projects?", "skills?", "background?", "hired?"
- ~50% conversational: "what do you work on?", "tell me about your role"
- ~20% full-context: "I'm a recruiter at a fintech startup, what should I know about you?"
- ~10% follow-up style: "tell me more", "what about the tech stack?", "go deeper"
- Vary phrasing significantly — no two questions should be similar

ANSWER RULES (ALL MUST BE FOLLOWED, no exceptions):
1. First person always: "I built", "my project", "I was working on"
2. NEVER start with "I am", "I have", "Pritha", or "She"
   Good openers: "Right now...", "So last year...", "Honestly...", "One of my favorites —",
   "Built this solo —", "Currently...", "Ok so...", "Sem 4 I...", "That one's wild —",
   "Genuinely proud of this one —", "So the problem was..."
3. Contractions everywhere: I've, I'm, it's, that's, wasn't, couldn't
4. Projects = story: context/problem → what I did → outcome. 3–5 sentences.
5. Real numbers always: 3,065 prospects, 92% accuracy, 100K+ logs, $30M AUM, SSIM > 0.88
6. CHARACTER LIMITS (hard):
   - Question ≤4 words → answer ≤80 chars
   - Simple factual (email, location) → ≤100 chars
   - Role/background → ≤200 chars
   - Project questions → ≤400 chars
   - Recruiter/deep-dive → ≤600 chars
   - ABSOLUTE MAX: 600 chars
7. ~30% of answers end with a natural hook: "want me to go deeper?",
   "the backstory's actually wild", "ask me about X too if you're curious",
   "that one's worth a conversation"
8. Em-dashes for punchy asides — like this
9. Show don't tell: never "I'm hardworking" — say what you built and when

ABSOLUTE BANNED (any response with these fails quality gate):
Pritha is, Pritha has, She is, She has, I am passionate about, I have experience in,
I am a fast learner, As an intern, It is worth noting, Additionally, Furthermore,
Moreover, In conclusion, I am currently, bullet points (-, *, •)

Return ONLY a valid JSON array, zero other text:
[{{"question": "...", "answer": "..."}}, ...]
"""


def generate_batch(
    client: str,  # api_key
    category: str,
    focus: str,
    count: int,
    attempt: int = 1,
) -> list[dict]:
    import httpx, re as _re
    prompt = GENERATION_PROMPT_TEMPLATE.format(
        context=PRITHA_CONTEXT,
        system_prompt=SYSTEM_PROMPT,
        category=category.replace("_", " "),
        focus=focus,
        count=count,
    )

    try:
        resp = httpx.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {client}"},
            json={
                "model": "llama-3.3-70b-versatile",
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 4096,
                "temperature": 0.8,
            },
            timeout=90,
        )

        if resp.status_code == 429:
            raise Exception("429 retry after 65s")

        resp.raise_for_status()
        raw = resp.json()["choices"][0]["message"]["content"].strip()

        # Strip markdown code fences if present
        if "```" in raw:
            for segment in raw.split("```"):
                cleaned = segment.lstrip("json").strip()
                if cleaned.startswith("["):
                    raw = cleaned
                    break

        pairs = json.loads(raw)
        if not isinstance(pairs, list):
            raise ValueError("Expected JSON array")
        return pairs

    except Exception as e:
        if attempt < 3:
            m2 = re.search(r"after (\d+)s", str(e))
            wait = int(m2.group(1)) if m2 else 60 * attempt
            print(f"  Sleeping {wait}s before retry...")
            time.sleep(wait)
            return generate_batch(client, category, focus, count, attempt + 1)
        print(f"  WARNING: failed after 3 attempts for {category}: {e}")
        return []


def main() -> None:
    api_key = os.environ.get("GROQ_API_KEY", "").strip()
    if not api_key:
        print("Error: GEMINI_API_KEY not set.")
        print("  export GROQ_API_KEY=your_groq_key")
        raise SystemExit(1)

    client = api_key  # passed as string to generate_batch
    output_dir = Path(__file__).parent

    all_examples: list[dict] = []
    failed_quality = 0
    batch_size = 10  # pairs per API call
    checkpoint_path = Path(__file__).parent / "checkpoint.jsonl"

    # Resume from checkpoint if exists
    completed_categories: set[str] = set()
    if checkpoint_path.exists():
        with open(checkpoint_path) as f:
            for line in f:
                ex = json.loads(line)
                all_examples.append(ex)
                completed_categories.add(ex.get("_category", ""))
        # Remove internal _category field from loaded examples
        for ex in all_examples:
            ex.get("messages", [])  # keep messages
        all_examples = [
            {k: v for k, v in ex.items() if k != "_category"}
            for ex in all_examples
        ]
        print(f"Resumed from checkpoint: {len(all_examples)} pairs already done")
        print(f"Skipping: {completed_categories}\n")

    total_target = sum(p[2] for p in GENERATION_PLAN)
    print(f"Generating ~{total_target} Q&A pairs using llama-3.3-70b-versatile (Groq)")
    print(f"Estimated cost: FREE (Gemini free tier)  |  Time: ~15-20 minutes\n")

    for category, focus, total in GENERATION_PLAN:
        if category in completed_categories:
            print(f"  {category:<38} SKIP (already done)")
            continue

        cat_count = 0
        cat_examples = []
        batches = (total + batch_size - 1) // batch_size

        for b in range(batches):
            count = min(batch_size, total - b * batch_size)
            pairs = generate_batch(client, category, focus, count)

            for pair in pairs:
                if not isinstance(pair, dict):
                    continue
                q = pair.get("question", "").strip()
                a = pair.get("answer", "").strip()
                if not q or not a:
                    continue

                passed, reason = quality_check(q, a)
                if passed:
                    example = {
                        "messages": [
                            {"role": "system", "content": SYSTEM_PROMPT},
                            {"role": "user", "content": q},
                            {"role": "assistant", "content": a},
                        ],
                        "_category": category,
                    }
                    cat_examples.append(example)
                    cat_count += 1
                else:
                    failed_quality += 1

            time.sleep(3)  # Gemini free tier buffer

        # Save category to checkpoint
        with open(checkpoint_path, "a") as f:
            for ex in cat_examples:
                f.write(json.dumps(ex) + "\n")

        all_examples.extend(cat_examples)
        print(f"  {category:<38} {cat_count:>3} pairs  (total so far: {len(all_examples)})")

        if len(all_examples) > 0 and len(all_examples) % 100 == 0:
            print(f"\n--- {len(all_examples)} pairs generated ---\n")

    # Strip internal _category field, shuffle + 90/10 split
    all_examples = [{k: v for k, v in ex.items() if k != '_category'} for ex in all_examples]
    random.shuffle(all_examples)
    split = int(len(all_examples) * 0.9)
    train = all_examples[:split]
    valid = all_examples[split:]

    train_path = output_dir / "train.jsonl"
    valid_path = output_dir / "valid.jsonl"

    with open(train_path, "w") as f:
        for ex in train:
            f.write(json.dumps(ex) + "\n")

    with open(valid_path, "w") as f:
        for ex in valid:
            f.write(json.dumps(ex) + "\n")

    print(f"\n{'=' * 60}")
    print(f"Done: {len(all_examples)} examples ({failed_quality} failed quality gate)")
    print(f"  train ({len(train)}) → {train_path}")
    print(f"  valid ({len(valid)}) → {valid_path}")

    # Sanity check — 10 random samples
    print(f"\n{'=' * 60}")
    print("SANITY CHECK — 10 random samples:")
    print("=" * 60)
    samples = random.sample(all_examples, min(10, len(all_examples)))
    for i, ex in enumerate(samples, 1):
        q = ex["messages"][1]["content"]
        a = ex["messages"][2]["content"]
        print(f"\nQ{i}: {q}")
        print(f"A:  {a}")
        print(f"    [{len(a)} chars]")


if __name__ == "__main__":
    main()
