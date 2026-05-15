"""
generate_critiques.py — generate balanced critiques for failure and correct chains
using HuggingFace transformers (no vLLM dependency).

Slower than vLLM (~3-5x) but compatible with any working PyTorch+CUDA setup,
since it uses whatever transformers/torch you already have installed.

For each record with target_source="llada", produces:
  - critique_text_failure : critique of the failed_chain (cleaned)
  - critique_text_correct : critique of the correct_chain (cleaned)
  - critique_failure_hallucinated : bool, True if failure critique claims
                                    correctness on a chain that was actually wrong

Critiques are cleaned at generation time. The cleanup pipeline handles:
  (1) Thinking-block stripping. Handles both standard <think>...</think>
      blocks AND the DeepSeek-R1 case where the chat template auto-inserts
      the opening <think> so only </think> appears in output.
  (2) Mid-sentence truncation. When the model burns its token budget in the
      <think> block, the post-think conclusion is cut off mid-word. Trims
      back to the last complete sentence.
  (3) Paragraph dedup. R1-Distill sometimes repeats the same concluding
      paragraph 3-6 times.
  (4) Sentence dedup within paragraphs.
  (5) Whitespace normalization.

Saves to a separate output file (does NOT overwrite the input). Supports resume.

Usage
-----
    CUDA_VISIBLE_DEVICES=0 python -m scripts.generate_critiques \\
        --data   ./data/gsm8k/mixed_training/triples.jsonl \\
        --output ./data/gsm8k/mixed_training/triples_critiques.jsonl

    # To set hallucinated failure critiques to empty string instead of just
    # flagging them:
    CUDA_VISIBLE_DEVICES=0 python -m scripts.generate_critiques \\
        --data   ./data/gsm8k/mixed_training/triples.jsonl \\
        --output ./data/gsm8k/mixed_training/triples_critiques.jsonl \\
        --clear_hallucinated
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


PROMPT_TEMPLATE = """You are reviewing a student's math solution. Analyze the reasoning carefully and identify any errors.

PROBLEM:
{question}

SOLUTION:
{chain}

Instructions:
- If the solution is fully correct, respond with exactly: "The solution is correct."
- If there is an error, identify the FIRST incorrect step and explain in 1-2 sentences what is wrong with it.
- Do not solve the problem yourself.
- Keep the response concise."""


# ---------------------------------------------------------------------------
# Cleanup helpers
# ---------------------------------------------------------------------------

# Phrases that indicate the critique claims the solution is correct.
_CORRECT_CLAIM = re.compile(
    r"\b("
    r"solution is correct"
    r"|answer is correct"
    r"|reasoning is correct"
    r"|correctly arrives? at"
    r"|correctly solves?"
    r"|correctly determines?"
    r"|correctly calculates?"
    r"|correctly identifies?"
    r"|solution is right"
    r"|solution is accurate"
    r"|approach is correct"
    r")\b",
    re.IGNORECASE,
)

# Phrases that indicate the critique acknowledges an error.
_ERROR_CLAIM = re.compile(
    r"\b(incorrect|wrong|mistake|error|flaw|not correct|isn'?t correct|fails? to)\b",
    re.IGNORECASE,
)


def _normalize_whitespace(text: str) -> str:
    """Collapse runs of horizontal whitespace; normalize paragraph breaks."""
    if not text:
        return text
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    return text.strip()


def _trim_to_last_sentence(text: str) -> str:
    """If text ends mid-sentence, trim back to the last complete sentence.

    A 'complete' sentence ends with .!? followed by whitespace or end-of-string.
    This avoids matching periods inside numbers like 11.25.
    """
    if not text:
        return text
    text = text.rstrip()
    if not text:
        return text
    # Already ends with sentence-ending punctuation (possibly with quotes/brackets)
    if re.search(r"[.!?][\"')\]]*$", text):
        return text
    # Find the last sentence-ending punctuation followed by whitespace
    last_boundary = -1
    for m in re.finditer(r"[.!?](?=\s)", text):
        last_boundary = m.end()
    if last_boundary > 0:
        return text[:last_boundary].rstrip()
    return text


def _dedup_paragraphs(text: str) -> str:
    """Remove duplicate paragraphs while preserving order."""
    if not text:
        return text
    paragraphs = re.split(r"\n\s*\n", text)
    seen: set[str] = set()
    out: list[str] = []
    for p in paragraphs:
        normalized = re.sub(r"\s+", " ", p.strip().lower())
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        out.append(p.strip())
    return "\n\n".join(out)


def _dedup_sentences(text: str) -> str:
    """Within each paragraph, remove duplicate sentences."""
    if not text:
        return text
    paragraphs = text.split("\n\n")
    out_paragraphs: list[str] = []
    for p in paragraphs:
        sentences = re.split(r"(?<=[.!?])\s+", p.strip())
        seen: set[str] = set()
        kept: list[str] = []
        for s in sentences:
            normalized = re.sub(r"\s+", " ", s.strip().lower())
            if not normalized or normalized in seen:
                continue
            seen.add(normalized)
            kept.append(s.strip())
        out_paragraphs.append(" ".join(kept))
    return "\n\n".join(p for p in out_paragraphs if p)


def clean_critique(raw: str) -> str:
    """Full cleanup pipeline. Returns a cleaned critique string.

    Handles thinking-block stripping (both standard and DeepSeek-R1 styles),
    mid-sentence truncation, paragraph/sentence repetition, and whitespace
    normalization.
    """
    if not raw or not raw.strip():
        return ""

    text = raw

    # (1) Strip thinking blocks.
    # DeepSeek-R1 case: chat template auto-inserts opening <think>, so output
    # contains only </think>. Split on it and keep what comes after.
    if "</think>" in text:
        text = text.split("</think>", 1)[1]
    # Standard case: remove complete <tag>...</tag> blocks.
    for tag in ("think", "thinking", "reasoning"):
        text = re.sub(
            f"<{tag}>.*?</{tag}>", "", text,
            flags=re.DOTALL | re.IGNORECASE,
        )

    text = text.strip()
    # If the entire output was reasoning (no </think>), fall back to the
    # last 500 chars of the raw text rather than returning empty.
    if not text:
        text = raw[-500:].strip()

    text = _normalize_whitespace(text)
    text = _trim_to_last_sentence(text)
    text = _dedup_paragraphs(text)
    text = _dedup_sentences(text)
    return text.strip()


def is_hallucinated_correct(critique: str) -> bool:
    """Detect a critique that claims correctness without flagging any error.

    Used on failure critiques (where predicted != expected). If the critique
    claims correctness but doesn't acknowledge any error, it's hallucinated.
    """
    if not critique or not critique.strip():
        return False
    has_correct_claim = bool(_CORRECT_CLAIM.search(critique))
    has_error_claim = bool(_ERROR_CLAIM.search(critique))
    return has_correct_claim and not has_error_claim


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data",   required=True, help="Input triples.jsonl")
    p.add_argument("--output", required=True, help="Output triples_critiques.jsonl")
    p.add_argument("--model",  default="deepseek-ai/DeepSeek-R1-0528-Qwen3-8B")
    p.add_argument("--max_new_tokens", type=int, default=1024)
    p.add_argument("--batch_size",     type=int, default=4)
    p.add_argument("--max_input_len",  type=int, default=6144)
    p.add_argument(
        "--clear_hallucinated",
        action="store_true",
        help="Set hallucinated failure critiques to empty string instead "
             "of just flagging them.",
    )
    return p.parse_args()


# ---------------------------------------------------------------------------
# Resume support
# ---------------------------------------------------------------------------

def load_existing(output_path: str) -> dict[tuple, dict]:
    if not os.path.exists(output_path):
        return {}
    done: dict[tuple, dict] = {}
    with open(output_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("target_source") != "llada":
                continue
            if "critique_text_failure" in rec and "critique_text_correct" in rec:
                key = (rec["question"], rec.get("predicted"))
                done[key] = rec
    return done


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------

@torch.no_grad()
def generate_batch(model, tokenizer, prompts, max_new_tokens, max_input_len, device):
    inputs = tokenizer(
        prompts, padding=True, return_tensors="pt",
        truncation=True, max_length=max_input_len,
    ).to(device)

    outputs = model.generate(
        input_ids=inputs.input_ids,
        attention_mask=inputs.attention_mask,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
        use_cache=True,
    )

    new_tokens = outputs[:, inputs.input_ids.shape[1]:]
    return tokenizer.batch_decode(new_tokens, skip_special_tokens=True)


def main():
    args   = parse_args()
    device = torch.device("cuda")

    with open(args.data) as f:
        records = [json.loads(line) for line in f if line.strip()]
    print(f"Loaded {len(records)} records from {args.data}")

    completed = load_existing(args.output)
    print(f"Already completed: {len(completed)} records")

    needs = []
    for idx, rec in enumerate(records):
        if rec.get("target_source") != "llada":
            continue
        key = (rec["question"], rec.get("predicted"))
        if key in completed:
            continue
        needs.append((idx, rec))
    print(f"To generate: {len(needs)} records ({len(needs) * 2} critiques)")

    if not needs:
        os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
        with open(args.output, "w") as f:
            for rec in records:
                key = (rec["question"], rec.get("predicted"))
                f.write(json.dumps(completed.get(key, rec)) + "\n")
        print(f"Nothing to do. Wrote pass-through → {args.output}")
        return

    print(f"\nLoading model: {args.model}")
    print("(first run will download from HuggingFace — ~16 GB)")
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        device_map=device,
        trust_remote_code=True,
    )
    model.eval()
    print("Model loaded.\n")

    all_prompts = []
    all_meta    = []
    for i, (_, rec) in enumerate(needs):
        for which, chain_field in [("failure", "failed_chain"),
                                   ("correct", "correct_chain")]:
            user_msg = PROMPT_TEMPLATE.format(
                question=rec["question"], chain=rec[chain_field],
            )
            prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": user_msg}],
                tokenize=False, add_generation_prompt=True,
            )
            all_prompts.append(prompt)
            all_meta.append((i, which))

    print(f"Generating {len(all_prompts)} critiques in batches of "
          f"{args.batch_size}…\n")

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    partial_path = args.output + ".partial"
    partial_f = open(partial_path, "a")

    # Accumulate raw outputs per record (we need both failure+correct before writing).
    accumulated: dict[int, dict] = {}
    t_start = time.time()
    n_hallucinated = 0
    n_cleared = 0

    for start in range(0, len(all_prompts), args.batch_size):
        end = min(start + args.batch_size, len(all_prompts))
        outs = generate_batch(
            model, tokenizer,
            all_prompts[start:end],
            args.max_new_tokens, args.max_input_len, device,
        )
        for (i, which), raw in zip(all_meta[start:end], outs):
            accumulated.setdefault(i, {})[which] = clean_critique(raw)

        # Write any records whose both critiques are now ready.
        for i in list(accumulated.keys()):
            entry = accumulated[i]
            if "failure" not in entry or "correct" not in entry:
                continue
            _, src_rec = needs[i]
            out_rec = dict(src_rec)
            out_rec["critique_text_failure"] = entry["failure"]
            out_rec["critique_text_correct"] = entry["correct"]

            # Flag hallucinated-correct on failure critique for failed chains.
            predicted = src_rec.get("predicted")
            expected = src_rec.get("expected")
            is_failed_chain = (
                predicted is not None
                and expected is not None
                and predicted != expected
            )
            hallucinated = (
                is_failed_chain
                and is_hallucinated_correct(out_rec["critique_text_failure"])
            )
            out_rec["critique_failure_hallucinated"] = hallucinated
            if hallucinated:
                n_hallucinated += 1
                if args.clear_hallucinated:
                    out_rec["critique_text_failure"] = ""
                    n_cleared += 1

            partial_f.write(json.dumps(out_rec) + "\n")
            partial_f.flush()
            del accumulated[i]

        done = end
        records_completed = (done - len(accumulated)) // 2
        elapsed = time.time() - t_start
        rate    = done / max(elapsed, 1e-6)
        eta     = (len(all_prompts) - done) / max(rate, 1e-6)
        print(f"  [{done}/{len(all_prompts)}] "
              f"({100*done/len(all_prompts):.1f}%)  "
              f"completed={records_completed}  "
              f"halluc={n_hallucinated}  "
              f"rate={rate:.2f}/s  eta={eta/60:.1f}min")

    partial_f.close()

    print("\nMerging output …")
    enriched = dict(completed)
    with open(partial_path) as f:
        for line in f:
            line = line.strip()
            if line:
                rec = json.loads(line)
                enriched[(rec["question"], rec.get("predicted"))] = rec

    with open(args.output, "w") as f:
        for rec in records:
            key = (rec["question"], rec.get("predicted"))
            if rec.get("target_source") != "llada":
                f.write(json.dumps(rec) + "\n")
            elif key in enriched:
                f.write(json.dumps(enriched[key]) + "\n")
            else:
                f.write(json.dumps(rec) + "\n")

    if os.path.exists(partial_path):
        os.remove(partial_path)

    print(f"Wrote final output → {args.output}")
    print(f"\nHallucinated-correct on failure critique: {n_hallucinated}")
    if args.clear_hallucinated:
        print(f"  Cleared to empty string: {n_cleared}")
    else:
        print(f"  Flagged but kept (pass --clear_hallucinated to drop them).")

    print("\n" + "=" * 72)
    print("SAMPLE CRITIQUES (spot-check)")
    print("=" * 72)
    shown = 0
    with open(args.output) as f:
        for line in f:
            rec = json.loads(line)
            if (rec.get("target_source") == "llada"
                    and "critique_text_failure" in rec and shown < 3):
                halluc_flag = rec.get("critique_failure_hallucinated", False)
                print(f"\n--- Sample {shown + 1} ---")
                print(f"Q: {rec['question'][:160]}...")
                print(f"Predicted (wrong): {rec.get('predicted')}  "
                      f"Expected: {rec.get('expected')}")
                print(f"\n  FAILURE critique (hallucinated={halluc_flag}, "
                      f"{len(rec['critique_text_failure'])} chars):")
                print(f"  {rec['critique_text_failure'][:400]}")
                print(f"\n  CORRECT critique "
                      f"({len(rec['critique_text_correct'])} chars):")
                print(f"  {rec['critique_text_correct'][:400]}")
                shown += 1


if __name__ == "__main__":
    main()