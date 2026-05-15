"""
prepare_mixed_data.py — consolidate multi-temperature failure data into a
single training corpus with style-matched targets where available.

What this does
--------------
For each (question, failed_chain) across the three temperature files:

1. Dedup by (question, predicted_answer). If a problem fails with the same
   predicted answer at multiple temperatures (which empirically happens often
   — T=0 and T=0.1 produce near-identical failures), keep one record only,
   preferring the lower temperature (closer to test-time conditions).

2. Choose the target chain. If LLaDA itself succeeded on this question at any
   temperature (lowest-T wins), use that correct generation as the target —
   it is in LLaDA's natural style and removes the style-shift confound. If
   LLaDA failed at every temperature ("always-failed" problems), fall back to
   GSM8K's ground-truth chain.

3. Filter out truncated failures (chains shorter than --min_chain_chars).

Output
------
data/gsm8k/mixed_training/triples.jsonl

Schema (drop-in compatible with FailureConditionedDataset):
    question           : str
    failed_chain       : str
    correct_chain      : str   ← target used by training
    target_source      : "llada" | "gsm8k"
    expected           : int
    predicted          : int   (the wrong answer in failed_chain)
    source_temp        : "00" | "01" | "04"  (where the failure came from)
    gsm8k_correct_chain: str   (preserved for diagnostics regardless of target)

Usage
-----
    python -m scripts.prepare_mixed_data
    python -m scripts.prepare_mixed_data --temps 00 01 04 --min_chain_chars 50
"""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--failures_dir", default="./data/gsm8k/llada_failures",
                   help="Directory with failure-only files train_temp{NN}_*.jsonl")
    p.add_argument("--baseline_dir", default="./data/gsm8k/llada_baseline",
                   help="Directory with all-generation files (has correct=True/False)")
    p.add_argument("--output_dir",   default="./data/gsm8k/mixed_training")
    p.add_argument("--output_name",  default="triples.jsonl")
    p.add_argument("--temps", nargs="+", default=["00", "10", "40"],
                   help="Temperature suffixes (lower-temp targets win)")
    p.add_argument("--run_suffix", default="1",
                   help="Suffix in filenames like 'train_temp00_1.jsonl'")
    p.add_argument("--min_chain_chars", type=int, default=50,
                   help="Drop failure chains shorter than this (likely truncated)")
    return p.parse_args()


def load_jsonl(path: str) -> list[dict]:
    if not os.path.exists(path):
        print(f"  WARNING: {path} does not exist — skipping")
        return []
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return records


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    # ──────────────────────────────────────────────────────────────────────
    # Step 1: Build a question → LLaDA-correct-chain lookup
    # ──────────────────────────────────────────────────────────────────────
    # Iterate temps in order; first hit wins → lowest-temp LLaDA-correct
    # is used as target. Lower temp is closer to the test-time deterministic
    # regime, so it's the most representative target style.

    llada_correct_by_question: dict[str, dict] = {}
    llada_correct_by_temp = defaultdict(int)

    print(f"{'='*70}")
    print("STEP 1: Build LLaDA-correct lookup (lowest-temp wins)")
    print(f"{'='*70}")
    for temp in args.temps:
        path = os.path.join(
            args.baseline_dir, f"train_temp{temp}_{args.run_suffix}.jsonl",
        )
        records = load_jsonl(path)
        n_correct = sum(1 for r in records if r.get("correct", False))
        print(f"  {path}: {len(records)} records, {n_correct} correct")
        for rec in records:
            if not rec.get("correct", False):
                continue
            q = rec["question"]
            if q in llada_correct_by_question:
                continue  # lower-temp already claimed it
            llada_correct_by_question[q] = {
                "llada_correct_chain": rec["llada_output"],
                "source_temp":         temp,
            }
            llada_correct_by_temp[temp] += 1

    total_with_llada = len(llada_correct_by_question)
    print(f"\nUnique questions with LLaDA-correct: {total_with_llada}")
    for temp in args.temps:
        print(f"  T=0.{temp:<3s}  contributed (lowest-temp wins): "
              f"{llada_correct_by_temp[temp]}")

    # ──────────────────────────────────────────────────────────────────────
    # Step 2: Build training pairs from failure records, dedup by
    # (question, predicted). Lower temp wins → keep the most deterministic
    # version of any given failure mode.
    # ──────────────────────────────────────────────────────────────────────

    seen_failures: dict[tuple, dict] = {}
    truncation_count = 0

    print(f"\n{'='*70}")
    print("STEP 2: Collect failures, dedup by (question, predicted_answer)")
    print(f"{'='*70}")
    for temp in args.temps:
        path = os.path.join(
            args.failures_dir, f"train_temp{temp}_{args.run_suffix}.jsonl",
        )
        records = load_jsonl(path)
        new_count = 0
        for rec in records:
            failed_chain = rec.get("failed_chain", "")
            if len(failed_chain.strip()) < args.min_chain_chars:
                truncation_count += 1
                continue
            key = (rec["question"], rec.get("predicted"))
            if key in seen_failures:
                continue  # already have this (question, predicted) at lower temp
            seen_failures[key] = {**rec, "source_temp": temp}
            new_count += 1
        print(f"  {path}: {len(records)} records, {new_count} new "
              f"(question, predicted) pairs added")

    print(f"\nTotal unique (question, predicted) failures: {len(seen_failures)}")
    print(f"Dropped truncated failures (< {args.min_chain_chars} chars): "
          f"{truncation_count}")

    # ──────────────────────────────────────────────────────────────────────
    # Step 3: Assemble final triples with the chosen target chains
    # ──────────────────────────────────────────────────────────────────────

    print(f"\n{'='*70}")
    print("STEP 3: Assemble training triples")
    print(f"{'='*70}")

    triples: list[dict] = []
    target_source_counts = defaultdict(int)
    source_temp_counts   = defaultdict(int)

    for (question, predicted), fr in seen_failures.items():
        if question in llada_correct_by_question:
            target_chain  = llada_correct_by_question[question]["llada_correct_chain"]
            target_source = "llada"
        else:
            # No LLaDA-correct at any temperature → fall back to GSM8K
            target_chain  = fr.get("correct_chain", "")
            target_source = "gsm8k"

        triples.append({
            "question":            question,
            "failed_chain":        fr["failed_chain"],
            "correct_chain":       target_chain,            # field name kept for drop-in compat
            "target_source":       target_source,
            "expected":            fr.get("expected"),
            "predicted":           predicted,
            "source_temp":         fr["source_temp"],
            # Preserve GSM8K chain for diagnostics even when the target is LLaDA
            "gsm8k_correct_chain": fr.get("correct_chain", ""),
        })
        target_source_counts[target_source] += 1
        source_temp_counts[fr["source_temp"]] += 1

    # ──────────────────────────────────────────────────────────────────────
    # Step 4: Write output, print summary
    # ──────────────────────────────────────────────────────────────────────

    out_path = os.path.join(args.output_dir, args.output_name)
    with open(out_path, "w") as f:
        for t in triples:
            f.write(json.dumps(t) + "\n")

    n = len(triples)
    if n == 0:
        print("\nNo records produced. Check input paths.")
        return

    avg_failed_len   = sum(len(t["failed_chain"])  for t in triples) / n
    avg_target_len   = sum(len(t["correct_chain"]) for t in triples) / n
    llada_lens = [len(t["correct_chain"]) for t in triples if t["target_source"] == "llada"]
    gsm8k_lens = [len(t["correct_chain"]) for t in triples if t["target_source"] == "gsm8k"]

    print(f"\n{'='*70}")
    print("MIXED TRAINING CORPUS — SUMMARY")
    print(f"{'='*70}")
    print(f"  Total triples: {n}")
    print(f"  Output path  : {out_path}")
    print()
    print(f"  Target source breakdown (style-matching coverage):")
    for src, c in sorted(target_source_counts.items()):
        print(f"    {src:8s}: {c:>5}  ({100*c/n:5.1f}%)")
    print()
    print(f"  Source temperature (which temp the failure came from):")
    for temp in args.temps:
        c = source_temp_counts.get(temp, 0)
        print(f"    T=0.{temp:<3s}: {c:>5}  ({100*c/n:5.1f}%)")
    print()
    print(f"  Chain length statistics (chars):")
    print(f"    Avg failed_chain : {avg_failed_len:>6.0f}")
    print(f"    Avg target chain : {avg_target_len:>6.0f}")
    if llada_lens:
        print(f"    Avg LLaDA target : {sum(llada_lens)/len(llada_lens):>6.0f}  "
              f"(n={len(llada_lens)})")
    if gsm8k_lens:
        print(f"    Avg GSM8K target : {sum(gsm8k_lens)/len(gsm8k_lens):>6.0f}  "
              f"(n={len(gsm8k_lens)})")

    # Sanity flags worth eyeballing
    print()
    print("  Sanity checks:")
    if llada_lens and gsm8k_lens:
        ratio = (sum(llada_lens)/len(llada_lens)) / (sum(gsm8k_lens)/len(gsm8k_lens))
        print(f"    LLaDA-target / GSM8K-target avg-length ratio: {ratio:.2f}")
        print(f"    (If ~3-4x, this confirms the style gap. LLaDA-style targets "
              f"should remove this distribution shift from training.)")
    llada_pct = 100 * target_source_counts.get("llada", 0) / n
    if llada_pct < 20:
        print(f"    NOTE: Only {llada_pct:.1f}% of targets are LLaDA-style. "
              f"Multi-temp mining may not have fully completed; rerun once "
              f"T=0.1 and T=0.4 finish for more coverage.")
    elif llada_pct > 60:
        print(f"    LLaDA-target coverage is {llada_pct:.1f}% — strong "
              f"style-matched majority.")
    else:
        print(f"    LLaDA-target coverage: {llada_pct:.1f}%.")


if __name__ == "__main__":
    main()