"""
adversarial_check.py
Adversarial conditioning check — validates that the model is actually
using the failure cross-attention and not ignoring it.

Protocol
--------
For each of N problems, generate three outputs:
  A) Baseline       — no failure conditioning
  B) Conditioned    — with the (genuine) failed chain as conditioning
  C) Adversarial    — with the CORRECT chain fed as a fake "failure"

Expected outcomes if conditioning is working productively:
  - acc(A) ≈ acc(B) OR acc(B) > acc(A)    (real conditioning helps or is neutral)
  - acc(C) < acc(A)                        (correct-as-fake-failure HURTS)

If acc(C) ≈ acc(A), the model is ignoring conditioning entirely.

Encoder modes
-------------
  --encoder_type minilm       : legacy MiniLM-based encoder (384-d, multi-chunk)
  --encoder_type llada_last   : LLaDA-8B last-token encoder (4096-d, single vector)

Text formats (llada_last only)
------------------------------
  --text_format qchain        : encode (question, chain)
  --text_format qcchain       : encode (question, critique, chain)
                                Records must include critique_text_failure
                                and critique_text_correct fields.

Embedding cache is optional in any mode. When unset, the encoder runs in live
mode for every chain (one LLaDA forward per chain). For known training records
the cache is faster; for fresh chains it doesn't matter.

Usage examples
--------------
v1 qchain (existing checkpoint):
    CUDA_VISIBLE_DEVICES=0 LLADA_FAILURE_DIM=4096 \\
    python -m scripts.adversarial_check \\
        --checkpoint ./checkpoints/llada_last_run/step_05000_final.pt \\
        --data       ./data/gsm8k/mixed_training/val_split.jsonl \\
        --failures   ./data/gsm8k/mixed_training/val_split.jsonl \\
        --n_problems 50 \\
        --encoder_type llada_last \\
        --text_format  qchain

v2 qcchain (new null-mix checkpoint, requires critique fields):
    CUDA_VISIBLE_DEVICES=0 LLADA_FAILURE_DIM=4096 \\
    python -m scripts.adversarial_check \\
        --checkpoint ./checkpoints/xattn_qcchain_v2/step_05000_final.pt \\
        --data       ./data/gsm8k/mixed_training/val_split.jsonl \\
        --failures   ./data/gsm8k/mixed_training/val_split.jsonl \\
        --n_problems 50 \\
        --encoder_type llada_last \\
        --text_format  qcchain
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys

import torch
from transformers import AutoModel, AutoTokenizer

from utils import ConditionedModelWrapper, load_checkpoint, freeze_base_model
from model import FailureEncoder, LLaDALastEncoder

sys.path.append(os.path.abspath("./LLaDA"))
from generate import generate


# ---------------------------------------------------------------------------
# Answer extraction
# ---------------------------------------------------------------------------

def extract_expected_answer(answer_str: str):
    """GSM8K ground truth has form '<reasoning> #### <integer>'."""
    parts = answer_str.split("####")
    if len(parts) == 2:
        try:
            return int(parts[1].strip().replace(",", ""))
        except ValueError:
            return None
    return None


def extract_predicted_answer(output_str: str):
    text = output_str.replace(",", "")
    explicit = re.search(
        r"(?:the answer is|answer\s*:\s*|=\s*)(-?\d+)\s*\.?\s*$",
        text, re.IGNORECASE,
    )
    if explicit:
        try:
            return int(explicit.group(1))
        except ValueError:
            pass
    boxed = re.search(r"\\boxed\{(-?\d+)\}", text)
    if boxed:
        try:
            return int(boxed.group(1))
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
# Generation config — matches baseline (temp=0 for adversarial check)
# ---------------------------------------------------------------------------

GEN_CONFIG = dict(
    steps=512,
    gen_length=512,
    block_length=8,
    temperature=0.0,
    cfg_scale=0.0,
    remasking="low_confidence",
    logits_eos_inf=False,
    confidence_eos_eot_inf=False,
)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True,
                   help="Path to trained cross-attention checkpoint (.pt)")
    p.add_argument("--data", required=True,
                   help="Path to test/val .jsonl. Provides 'expected' answers. "
                        "Records must have 'question' field. If --failures is "
                        "this same file, must also have 'failed_chain' / "
                        "'correct_chain' fields.")
    p.add_argument("--failures", required=True,
                   help="Path to .jsonl with (question, failed_chain, "
                        "correct_chain) records. For qcchain mode, must also "
                        "have critique_text_failure and critique_text_correct.")
    p.add_argument("--model_path", default="./model/llada-8b-instruct")
    p.add_argument("--n_problems", type=int, default=50)
    p.add_argument("--device", default="cuda")
    p.add_argument("--output", default="./data/gsm8k/adversarial_check.json")
    p.add_argument("--encoder_type", choices=["minilm", "llada_last"],
                   default="llada_last")
    p.add_argument("--text_format", default="qchain",
                   choices=["qchain", "qcchain"],
                   help="(llada_last only) qchain: encode (q, chain). "
                        "qcchain: encode (q, critique, chain).")
    p.add_argument("--embedding_cache", default=None,
                   help="Optional precomputed cache for llada_last encoder. "
                        "When absent, live encoding is used.")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Generation helper
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_generation(model_or_wrapper, tokenizer, question: str, device) -> str:
    messages = [{"role": "user", "content": question}]
    prompt   = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=False,
    )
    encoded  = tokenizer(
        [prompt], add_special_tokens=False,
        padding=True, return_tensors="pt",
    )
    input_ids      = encoded["input_ids"].to(device)
    attention_mask = encoded["attention_mask"].to(device)

    out = generate(model_or_wrapper, input_ids, attention_mask, **GEN_CONFIG)
    return tokenizer.decode(out[0, input_ids.shape[1]:], skip_special_tokens=True)


# ---------------------------------------------------------------------------
# Encoder helper — branches qchain / qcchain transparently
# ---------------------------------------------------------------------------

def encode_chain(encoder, chain: str, question: str,
                 critique: str | None, text_format: str,
                 device, encoder_type: str):
    """
    Return (embeddings, mask, bias) for a single (question, chain[, critique]).
    Handles the qchain / qcchain branching at the call site so the rest of
    main() doesn't need to.
    """
    if encoder_type == "llada_last" and text_format == "qcchain":
        if critique is None:
            critique = ""
        embs, mask = encoder.encode_batch(
            [chain], questions=[question], critiques=[critique], device=device,
        )
    else:
        embs, mask = encoder.encode_batch(
            [chain], questions=[question], device=device,
        )
    bias = FailureEncoder.make_attn_bias(mask, dtype=torch.bfloat16).to(device)
    return embs, mask, bias


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    device = torch.device(args.device)

    # ── Sanity checks ──────────────────────────────────────────────────────
    if args.encoder_type == "llada_last":
        if os.environ.get("LLADA_FAILURE_DIM") != "4096":
            print(f"WARNING: --encoder_type=llada_last expects "
                  f"LLADA_FAILURE_DIM=4096, current value is "
                  f"'{os.environ.get('LLADA_FAILURE_DIM', '<unset>')}'. "
                  "If the checkpoint was trained with 4096-d K/V, loading "
                  "with 384-d K/V will produce a shape mismatch.")
    if args.text_format == "qcchain" and args.encoder_type != "llada_last":
        raise SystemExit("--text_format qcchain only supported with "
                         "--encoder_type llada_last")

    # ── Load model ─────────────────────────────────────────────────────────
    print("Loading LLaDA-8B-Instruct …")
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

    for _, module in model.named_modules():
        if "failure_cross_attn" in str(type(module).__name__):
            module.to(dtype=torch.bfloat16)

    freeze_base_model(model)

    print(f"Loading checkpoint: {args.checkpoint}")
    load_checkpoint(args.checkpoint, model)

    # ── Failure encoder ────────────────────────────────────────────────────
    if args.encoder_type == "minilm":
        encoder = FailureEncoder(device="cpu")
        print("Encoder backend: MiniLM-L6-v2 (384-d, multi-chunk)")
    else:
        encoder = LLaDALastEncoder(
            cache_path=args.embedding_cache,
            llada_model=model,
            llada_tokenizer=tokenizer,
            text_format=args.text_format,
        )
        cache_status = ("cached + live fallback" if args.embedding_cache
                        else "live only")
        print(f"Encoder backend: LLaDA-last "
              f"(4096-d, text_format={args.text_format}, {cache_status})")

    # ── Load problems and failure records ──────────────────────────────────
    test_problems: list[dict] = []
    with open(args.data) as f:
        for line in f:
            line = line.strip()
            if line:
                test_problems.append(json.loads(line))

    failure_by_question: dict[str, dict] = {}
    with open(args.failures) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            q = rec.get("question", "")
            if q:
                failure_by_question[q] = rec

    paired: list[tuple[dict, dict]] = []
    for prob in test_problems:
        q = prob["question"]
        if q in failure_by_question:
            paired.append((prob, failure_by_question[q]))
        if len(paired) >= args.n_problems:
            break

    if len(paired) < args.n_problems:
        print(f"WARNING: only {len(paired)} paired problems found "
              f"(requested {args.n_problems}). Proceeding with what's available.")

    print(f"\nRunning experiment on {len(paired)} problems …\n")
    print(f"{'#':<4} {'Expected':<10} {'Baseline':<10} "
          f"{'Conditioned':<12} {'Adversarial':<12}")
    print("-" * 60)

    results = []

    for idx, (problem, failure_rec) in enumerate(paired):
        question = problem["question"]
        # If the problem record itself has 'expected', use it; else fall back to GSM8K parse
        expected = problem.get("expected")
        if expected is None and "answer" in problem:
            expected = extract_expected_answer(problem["answer"])

        # Failed chain field varies between training and test files
        failed_chain = (failure_rec.get("llada_output")
                        or failure_rec.get("failed_chain", ""))
        correct_chain = re.sub(
            r"<<[^>]+>>",
            "",
            failure_rec.get("correct_chain", ""),
        ).strip()

        # qcchain mode: pull critiques per chain
        if args.text_format == "qcchain":
            crit_failure = failure_rec.get("critique_text_failure", "") or ""
            crit_correct = failure_rec.get("critique_text_correct", "") or ""
            if not crit_failure and not crit_correct:
                print(f"  WARNING: idx={idx} record has no critique fields; "
                      "qcchain encoder will see empty critique strings.")
        else:
            crit_failure = None
            crit_correct = None

        # ── A: Baseline — no conditioning ──────────────────────────────────
        out_baseline  = run_generation(model, tokenizer, question, device)
        pred_baseline = extract_predicted_answer(out_baseline)

        # ── B: Conditioned — genuine failed chain ───────────────────────────
        fail_embs, _, fail_bias = encode_chain(
            encoder, failed_chain, question, crit_failure,
            args.text_format, device, args.encoder_type,
        )
        cond_wrapper = ConditionedModelWrapper(model, fail_embs, fail_bias)
        out_cond  = run_generation(cond_wrapper, tokenizer, question, device)
        pred_cond = extract_predicted_answer(out_cond)

        # ── C: Adversarial — correct chain fed as fake failure ──────────────
        adv_embs, _, adv_bias = encode_chain(
            encoder, correct_chain, question, crit_correct,
            args.text_format, device, args.encoder_type,
        )
        adv_wrapper = ConditionedModelWrapper(model, adv_embs, adv_bias)
        out_adv  = run_generation(adv_wrapper, tokenizer, question, device)
        pred_adv = extract_predicted_answer(out_adv)

        baseline_correct = expected is not None and pred_baseline == expected
        cond_correct     = expected is not None and pred_cond     == expected
        adv_correct      = expected is not None and pred_adv      == expected

        results.append({
            "question":    question,
            "expected":    expected,
            "baseline":    {"predicted": pred_baseline, "correct": baseline_correct},
            "conditioned": {"predicted": pred_cond,     "correct": cond_correct},
            "adversarial": {"predicted": pred_adv,      "correct": adv_correct},
            "outputs": {
                "baseline":    out_baseline,
                "conditioned": out_cond,
                "adversarial": out_adv,
            },
        })

        b_mark = "✓" if baseline_correct else "✗"
        c_mark = "✓" if cond_correct     else "✗"
        a_mark = "✓" if adv_correct      else "✗"
        print(
            f"{idx+1:<4} {str(expected):<10} "
            f"{str(pred_baseline):<10} {b_mark}  "
            f"{str(pred_cond):<12} {c_mark}  "
            f"{str(pred_adv):<12} {a_mark}"
        )

    # ── Aggregate statistics ────────────────────────────────────────────────
    N = len(results)
    acc_baseline = sum(r["baseline"]["correct"]    for r in results) / N
    acc_cond     = sum(r["conditioned"]["correct"] for r in results) / N
    acc_adv      = sum(r["adversarial"]["correct"] for r in results) / N

    delta_real = acc_cond - acc_baseline   # what null-mix is trying to flip positive
    delta_adv  = acc_adv  - acc_baseline   # should be negative if conditioning is content-sensitive

    print("\n" + "=" * 60)
    print(f"RESULTS SUMMARY  (encoder={args.encoder_type}, "
          f"text_format={args.text_format})")
    print("=" * 60)
    print(f"  A) Baseline      accuracy: {acc_baseline:.1%}  (no conditioning)")
    print(f"  B) Conditioned   accuracy: {acc_cond:.1%}  (genuine failed chain)")
    print(f"  C) Adversarial   accuracy: {acc_adv:.1%}  (correct chain as fake failure)")
    print()
    print(f"  Δ_real  (cond - baseline): {delta_real:+.1%}")
    print(f"  Δ_adv   (adv  - baseline): {delta_adv:+.1%}")
    print()

    # ── Interpretation ──────────────────────────────────────────────────────
    if delta_real >= 0.05 and delta_adv <= -0.05:
        verdict = ("✓ HEALTHY CONDITIONING\n"
                   "  Real conditioning helps AND fake conditioning hurts. "
                   "This is the ideal pattern for proceeding to K-rollout.")
    elif delta_real >= 0 and delta_adv <= -0.05:
        verdict = ("✓ CONTENT-SENSITIVE CONDITIONING\n"
                   "  Adversarial hurts, real is neutral-to-helpful. "
                   "Proceed to K-rollout.")
    elif delta_real < 0 and delta_adv <= delta_real:
        verdict = ("~ CONDITIONING ACTIVE BUT NOT HELPFUL\n"
                   "  The cross-attention reads the embedding, but real "
                   "conditioning hurts accuracy. This is the v1 pattern; "
                   "if seen on v2 the null-mix didn't fix the issue.")
    elif abs(delta_real) < 0.02 and abs(delta_adv) < 0.02:
        verdict = ("✗ CONDITIONING IGNORED\n"
                   "  Neither real nor adversarial conditioning moves accuracy "
                   "meaningfully. The cross-attention is being ignored.")
    else:
        verdict = (f"? AMBIGUOUS\n"
                   f"  Δ_real={delta_real:+.1%}, Δ_adv={delta_adv:+.1%}. "
                   "Inspect per-problem outputs before deciding.")

    print(verdict)

    if hasattr(encoder, "stats"):
        s = encoder.stats()
        print(f"\n  Encoder: {s['cache_hits']} cache hits, "
              f"{s['live_calls']} live calls, text_format={s.get('text_format', '?')}")

    # ── Save full results ────────────────────────────────────────────────────
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    summary = {
        "checkpoint":  args.checkpoint,
        "encoder_type": args.encoder_type,
        "text_format": args.text_format,
        "n_problems":  N,
        "accuracy": {
            "baseline":    round(acc_baseline, 4),
            "conditioned": round(acc_cond,     4),
            "adversarial": round(acc_adv,      4),
        },
        "delta_real": round(delta_real, 4),
        "delta_adv":  round(delta_adv, 4),
        "results": results,
    }
    with open(args.output, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nFull results saved → {args.output}")


if __name__ == "__main__":
    main()