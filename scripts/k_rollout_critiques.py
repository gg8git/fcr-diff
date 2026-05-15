"""
k_rollout_critiques.py — generate critiques for failed pass-1 chains.

For each problem in the baseline K-rollout cache where pass-1 (sample[0])
got the wrong answer, generate one critique using DeepSeek-R1-Distill.
Save (problem_idx, question, pass1_chain, critique) tuples, streaming
to disk so partial runs survive crashes.

The critique is shared by Arms 3, 4, 5 in k_rollout_pass2.py — guarantees
critique parity across arms.

Output JSONL schema:
    {
      "global_problem_idx": int,
      "question": str,
      "expected": int,
      "pass1_chain": str,
      "pass1_predicted": int|null,
      "critique": str,
      "hallucinated_correct": bool
    }

Usage
-----
    CUDA_VISIBLE_DEVICES=0 python -m scripts.k_rollout_critiques \\
        --baseline_dir ./results/baseline_curve \\
        --output       ./results/k_rollout/critiques.jsonl \\
        --critic_model deepseek-ai/DeepSeek-R1-Distill-Qwen-14B
"""

from __future__ import annotations

import argparse
import json
import os
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# Reuse the cleaning helpers from generate_critiques.py.
from scripts.generate_critiques import (
    PROMPT_TEMPLATE,
    clean_critique,
    is_hallucinated_correct,
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--baseline_dir", default="./results/baseline_curve",
                   help="Directory containing baseline shard JSONLs.")
    p.add_argument("--output", required=True,
                   help="Output JSONL with one critique per failed pass-1.")
    p.add_argument("--critic_model",
                   default="deepseek-ai/DeepSeek-R1-Distill-Qwen-14B")
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--max_new_tokens", type=int, default=1024)
    p.add_argument("--max_input_len", type=int, default=3072)
    p.add_argument("--n_limit", type=int, default=-1,
                   help="If > 0, process only the first N pending records "
                        "(useful for smoke-testing).")
    return p.parse_args()


def load_baseline_records(baseline_dir: str) -> list[dict]:
    """Load all baseline shard JSONLs into a flat list, sorted by global idx."""
    recs: list[dict] = []
    for fname in sorted(os.listdir(baseline_dir)):
        if not fname.endswith(".jsonl") or "_summary" in fname:
            continue
        path = os.path.join(baseline_dir, fname)
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line:
                    recs.append(json.loads(line))
    recs.sort(key=lambda r: r["global_problem_idx"])
    return recs


def load_existing(output_path: str) -> dict[int, dict]:
    """Map problem_idx → existing critique record for resume."""
    done: dict[int, dict] = {}
    if not os.path.exists(output_path):
        return done
    with open(output_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            done[rec["global_problem_idx"]] = rec
    return done


@torch.no_grad()
def generate_batch(model, tokenizer, prompts: list[str],
                   max_new_tokens: int, max_input_len: int,
                   device) -> list[str]:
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
    args = parse_args()
    device = torch.device("cuda")

    print(f"Loading baseline cache from {args.baseline_dir} …")
    baseline = load_baseline_records(args.baseline_dir)
    print(f"  {len(baseline)} baseline records loaded")

    # Filter to records where pass-1 was wrong (and expected/predicted are known)
    pending: list[dict] = []
    for rec in baseline:
        expected = rec.get("expected")
        preds    = rec.get("predictions", [])
        if expected is None or not preds:
            continue
        pass1_pred = preds[0]
        if pass1_pred == expected:
            continue
        pending.append({
            "global_problem_idx": rec["global_problem_idx"],
            "question":           rec["question"],
            "expected":           expected,
            "pass1_chain":        rec["samples"][0],
            "pass1_predicted":    pass1_pred,
        })
    print(f"  {len(pending)} records need critiques (pass-1 wrong)")

    # Resume: skip records already in the output file
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    done = load_existing(args.output)
    print(f"  {len(done)} already in {args.output} — will skip")

    todo = [r for r in pending if r["global_problem_idx"] not in done]
    if args.n_limit > 0:
        todo = todo[:args.n_limit]
        print(f"  --n_limit={args.n_limit} → processing {len(todo)} records")

    if not todo:
        print("Nothing to do.")
        return

    # Build prompts
    print(f"Loading critic model: {args.critic_model}")
    tokenizer = AutoTokenizer.from_pretrained(args.critic_model,
                                              trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        args.critic_model,
        torch_dtype=torch.bfloat16,
        device_map=device,
        trust_remote_code=True,
    )
    model.eval()
    print("Critic model loaded.\n")

    # Stream-append output
    out_f = open(args.output, "a")
    t_start = time.time()

    # Build all prompts up front, then batch
    all_prompts: list[str] = []
    for rec in todo:
        user_msg = PROMPT_TEMPLATE.format(
            question=rec["question"], chain=rec["pass1_chain"],
        )
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": user_msg}],
            tokenize=False, add_generation_prompt=True,
        )
        all_prompts.append(prompt)

    n_total = len(all_prompts)
    for start in range(0, n_total, args.batch_size):
        end = min(start + args.batch_size, n_total)
        raw_outs = generate_batch(
            model, tokenizer,
            all_prompts[start:end],
            args.max_new_tokens, args.max_input_len, device,
        )
        for i, raw in enumerate(raw_outs):
            rec = todo[start + i]
            critique = clean_critique(raw)
            hallucinated = is_hallucinated_correct(critique)

            out_rec = {
                "global_problem_idx":   rec["global_problem_idx"],
                "question":             rec["question"],
                "expected":             rec["expected"],
                "pass1_chain":          rec["pass1_chain"],
                "pass1_predicted":      rec["pass1_predicted"],
                "critique":             critique,
                "hallucinated_correct": hallucinated,
            }
            out_f.write(json.dumps(out_rec) + "\n")
            out_f.flush()

        elapsed = time.time() - t_start
        rate    = end / max(elapsed, 1e-6)
        eta     = (n_total - end) / max(rate, 1e-6)
        print(f"  [{end}/{n_total}] "
              f"({100*end/n_total:.1f}%)  rate={rate:.2f}/s  eta={eta/60:.1f}min")

    out_f.close()

    # Summary
    halluc = sum(1 for r in load_existing(args.output).values()
                 if r.get("hallucinated_correct"))
    print(f"\nDone. {n_total} critiques written → {args.output}")
    print(f"Hallucinated-correct on failure: {halluc}/{len(load_existing(args.output))}")


if __name__ == "__main__":
    main()