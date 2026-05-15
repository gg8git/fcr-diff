"""
k_rollout_baseline.py — independent-sampling baseline for the K-rollout curve.

For each test problem, generates K_MAX=5 independent samples at T=0.5. Computes
pass@K oracle and pass@K majority for K ∈ {1, 2, 3, 5}.

Resume support
--------------
On startup, the script reads the existing shard output JSONL (if it exists)
and skips any global_problem_idx already present. Appends new records to the
same file. This lets you:

  - Re-run with a larger --n_problems to extend an existing run (only the
    new indices generate)
  - Resume a crashed run without losing work

Sharding
--------
Each shard processes problems[shard_id::num_shards]. Launch one process per GPU:
    CUDA_VISIBLE_DEVICES=3 python -m scripts.k_rollout_baseline \
        --shard_id 0 --num_shards 4 --n_problems 500
    CUDA_VISIBLE_DEVICES=4 python -m scripts.k_rollout_baseline \
        --shard_id 1 --num_shards 4 --n_problems 500
    ...

Seeding is deterministic per (global_problem_idx, sample_idx) so shards launched
at different times produce non-overlapping seeds and full results are reproducible.

Single-shard extension
----------------------
To extend an existing num_shards=1 run from n=200 to n=500:
    CUDA_VISIBLE_DEVICES=0 python -m scripts.k_rollout_baseline \
        --shard_id 0 --num_shards 1 --n_problems 500 --batch_size 5
The script reads the existing 200 records, computes global_problem_idx for
each of the n=500 slots, and only generates for indices 200..499.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter

import torch
from transformers import AutoModel, AutoTokenizer

sys.path.append(os.path.abspath("./LLaDA"))
from generate import generate  # noqa: E402


# ---------------------------------------------------------------------------
# Generation config
# ---------------------------------------------------------------------------

GEN_CONFIG = dict(
    steps=512,
    gen_length=512,
    block_length=8,
    temperature=0.5,
    cfg_scale=0.0,
    remasking="low_confidence",
    logits_eos_inf=False,
    confidence_eos_eot_inf=False,
)

K_VALUES = [1, 2, 3, 5]
K_MAX = max(K_VALUES)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", default="./model/llada-8b-instruct")
    p.add_argument("--test_data",  default="./data/gsm8k/raw/test.jsonl")
    p.add_argument("--output_dir", default="./results/baseline_curve")
    p.add_argument("--n_problems", type=int, default=200)
    p.add_argument("--shard_id",   type=int, default=0)
    p.add_argument("--num_shards", type=int, default=1)
    p.add_argument("--batch_size", type=int, default=5)
    p.add_argument("--base_seed",  type=int, default=42)
    p.add_argument("--device",     default="cuda")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Answer extraction
# ---------------------------------------------------------------------------

def extract_expected_answer(answer_str: str):
    parts = answer_str.split("####")
    if len(parts) == 2:
        try:
            return int(parts[1].strip().replace(",", ""))
        except ValueError:
            return None
    return None


def extract_predicted_answer(output_str: str):
    if not output_str:
        return None
    text = output_str.replace(",", "")

    boxed = re.search(r"\\boxed\{(-?\d+)\}", text)
    if boxed:
        try:
            return int(boxed.group(1))
        except ValueError:
            pass

    explicit = re.search(
        r"(?:the answer is|answer\s*:\s*|=\s*)(-?\d+)\s*\.?\s*$",
        text, re.IGNORECASE,
    )
    if explicit:
        try:
            return int(explicit.group(1))
        except ValueError:
            pass

    integers = re.findall(r"-?\b\d+\b(?!\.\d)", text)
    if integers:
        try:
            return int(integers[-1])
        except ValueError:
            pass
    return None


# ---------------------------------------------------------------------------
# Data loading + sharding
# ---------------------------------------------------------------------------

def load_test_problems(path: str, n_problems: int,
                       shard_id: int, num_shards: int):
    problems = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                problems.append(json.loads(line))
    problems = problems[:n_problems]
    return problems[shard_id::num_shards]


# ---------------------------------------------------------------------------
# K-sample generation
# ---------------------------------------------------------------------------

@torch.no_grad()
def generate_K_samples(model, tokenizer, question: str, K: int,
                       batch_size: int, base_seed: int,
                       global_problem_idx: int, device) -> list[str]:
    messages = [{"role": "user", "content": question}]
    prompt = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=False,
    )
    encoded = tokenizer(
        [prompt], add_special_tokens=False, padding=True, return_tensors="pt",
    )
    input_ids = encoded["input_ids"].to(device)
    attn_mask = encoded["attention_mask"].to(device)
    prompt_len = input_ids.shape[1]

    samples: list[str] = []
    for offset in range(0, K, batch_size):
        n = min(batch_size, K - offset)
        batched_ids  = input_ids.repeat(n, 1)
        batched_attn = attn_mask.repeat(n, 1)
        torch.manual_seed(base_seed + global_problem_idx * K_MAX + offset)

        out = generate(model, batched_ids, batched_attn, **GEN_CONFIG)
        for i in range(n):
            decoded = tokenizer.decode(out[i, prompt_len:], skip_special_tokens=True)
            samples.append(decoded)

    return samples


# ---------------------------------------------------------------------------
# Pass@K computation
# ---------------------------------------------------------------------------

def compute_pass_at_k(predictions: list, expected, K_values: list[int]) -> dict:
    result = {}
    for K in K_values:
        first_K = predictions[:K]
        oracle_correct = any(
            p is not None and p == expected for p in first_K
        )
        non_none = [p for p in first_K if p is not None]
        if non_none:
            most_common, _ = Counter(non_none).most_common(1)[0]
            majority_correct = (most_common == expected)
        else:
            majority_correct = False
        result[f"pass@{K}_oracle"]   = oracle_correct
        result[f"pass@{K}_majority"] = majority_correct
    return result


# ---------------------------------------------------------------------------
# Resume helpers
# ---------------------------------------------------------------------------

def load_existing_records(path: str) -> tuple[list[dict], set[int]]:
    """Read existing JSONL output, return (records, set of global_problem_idx)."""
    records: list[dict] = []
    indices: set[int] = set()
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return records, indices
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                records.append(rec)
                indices.add(rec["global_problem_idx"])
            except (json.JSONDecodeError, KeyError):
                # Tolerate corrupt lines from a crashed run
                continue
    return records, indices


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args   = parse_args()
    device = torch.device(args.device)
    os.makedirs(args.output_dir, exist_ok=True)

    shard_tag = f"shard_{args.shard_id:02d}_of_{args.num_shards:02d}"
    out_path  = os.path.join(args.output_dir, f"{shard_tag}.jsonl")

    # ── Resume: load existing records and the set of completed indices ────
    results, existing_indices = load_existing_records(out_path)
    if existing_indices:
        print(f"[shard {args.shard_id}/{args.num_shards}] Resume: "
              f"{len(existing_indices)} records already in {out_path} — "
              f"will skip those indices.")
        f_out = open(out_path, "a")  # append, don't truncate
    else:
        f_out = open(out_path, "w")

    # ── Load problems for this shard ──────────────────────────────────────
    problems = load_test_problems(
        args.test_data, args.n_problems, args.shard_id, args.num_shards,
    )
    print(f"[shard {args.shard_id}/{args.num_shards}] {len(problems)} problems "
          f"in shard (of {args.n_problems} total in run)")

    # Pre-compute todo count for progress reporting
    todo_problems = []
    for local_idx, prob in enumerate(problems):
        global_problem_idx = local_idx * args.num_shards + args.shard_id
        if global_problem_idx not in existing_indices:
            todo_problems.append((local_idx, global_problem_idx, prob))
    print(f"[shard {args.shard_id}/{args.num_shards}] {len(todo_problems)} new "
          f"problems to generate; {len(existing_indices)} already done\n")

    # ── Load model only if there's actual work to do ──────────────────────
    model = tokenizer = None
    if todo_problems:
        print(f"[shard {args.shard_id}/{args.num_shards}] Loading model …")
        model = AutoModel.from_pretrained(
            args.model_path,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
        ).to(device).eval()

        tokenizer = AutoTokenizer.from_pretrained(
            args.model_path, trust_remote_code=True,
        )
        if tokenizer.padding_side != "left":
            tokenizer.padding_side = "left"
    else:
        print(f"[shard {args.shard_id}/{args.num_shards}] Nothing to generate; "
              "all problems already done. Writing summary and exiting.")

    # ── Generate ──────────────────────────────────────────────────────────
    n_done_this_run = 0
    for local_idx, global_problem_idx, prob in todo_problems:
        question = prob["question"]
        expected = extract_expected_answer(prob["answer"])

        samples = generate_K_samples(
            model, tokenizer, question, K_MAX, args.batch_size,
            args.base_seed, global_problem_idx, device,
        )
        predictions = [extract_predicted_answer(s) for s in samples]
        metrics     = compute_pass_at_k(predictions, expected, K_VALUES)

        rec = {
            "global_problem_idx": global_problem_idx,
            "question":   question,
            "expected":   expected,
            "samples":    samples,
            "predictions": predictions,
            **metrics,
        }
        results.append(rec)
        n_done_this_run += 1

        f_out.write(json.dumps(rec) + "\n")
        f_out.flush()

        marks = " ".join(
            ("✓" if p is not None and p == expected else "✗") for p in predictions
        )
        print(f"  [{n_done_this_run:>3}/{len(todo_problems)}]  "
              f"global={global_problem_idx:<4}  "
              f"expected={str(expected):<7}  "
              f"preds={str(predictions):<40}  {marks}  "
              f"p@5o={metrics['pass@5_oracle']}  p@5m={metrics['pass@5_majority']}")

    f_out.close()

    # ── Summary across all records on disk (existing + new this run) ──────
    n = len(results)
    summary = {
        "shard_id":    args.shard_id,
        "num_shards":  args.num_shards,
        "n_problems_in_shard": n,
        "n_problems_total_requested": args.n_problems,
        "n_generated_this_run": n_done_this_run,
        "n_resumed":  len(existing_indices),
        "temperature": GEN_CONFIG["temperature"],
        "K_max":       K_MAX,
        "base_seed":   args.base_seed,
    }
    if n > 0:
        for K in K_VALUES:
            summary[f"pass@{K}_oracle"]   = round(
                sum(r[f"pass@{K}_oracle"]   for r in results) / n, 4,
            )
            summary[f"pass@{K}_majority"] = round(
                sum(r[f"pass@{K}_majority"] for r in results) / n, 4,
            )

    summary_path = os.path.join(args.output_dir, f"{shard_tag}_summary.json")
    with open(summary_path, "w") as fs:
        json.dump(summary, fs, indent=2)

    print(f"\n{'='*68}")
    print(f"Shard {args.shard_id}/{args.num_shards} complete.")
    print(f"  Results : {out_path}  ({n} records total, {n_done_this_run} new)")
    print(f"  Summary : {summary_path}")
    print(f"{'='*68}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()