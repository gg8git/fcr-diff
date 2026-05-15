"""
k_rollout_pass2.py — generate pass-2 outputs for one K-rollout arm.

Two modes, selected by --mode:

  conditioned : Apply failure-conditioned cross-attention via a loaded
                xattn_* checkpoint. Encoder reads (question, pass1_chain
                [, critique]) per --text_format. Used for Arms 3 (qchain)
                and 4 (qcchain).

  prepended   : No cross-attention; instead, prepend pass1_chain + critique
                into the LLaDA prompt as text. Uses base LLaDA. Used for
                Arm 5.

For every problem in the critique cache, generate one pass-2 output and
stream to disk. Resumable: rerunning skips problems already in the output.

Output JSONL schema (one record per problem):
    {
      "global_problem_idx": int,
      "arm": "qchain" | "qcchain" | "prepended",
      "question": str,
      "expected": int,
      "pass1_predicted": int|null,
      "pass1_chain": str,
      "critique": str,
      "pass2_output": str,
      "pass2_predicted": int|null,
      "pass2_correct": bool
    }

Usage
-----
Arm 3 (cross-attn + qchain encoder) with v1 (existing) checkpoint:

    CUDA_VISIBLE_DEVICES=0 LLADA_FAILURE_DIM=4096 \\
    python -m scripts.k_rollout_pass2 \\
        --mode conditioned \\
        --arm_name v1_qchain \\
        --checkpoint ./checkpoints/llada_last_run/step_05000_final.pt \\
        --text_format qchain \\
        --critiques  ./results/k_rollout/critiques.jsonl \\
        --output     ./results/k_rollout/pass2_v1_qchain.jsonl

Arm 3 (cross-attn + qchain) with v2 (null-mix) checkpoint:

    CUDA_VISIBLE_DEVICES=0 LLADA_FAILURE_DIM=4096 \\
    python -m scripts.k_rollout_pass2 \\
        --mode conditioned \\
        --arm_name v2_qchain \\
        --checkpoint ./checkpoints/xattn_qchain_v2/step_05000_final.pt \\
        --text_format qchain \\
        --critiques  ./results/k_rollout/critiques.jsonl \\
        --output     ./results/k_rollout/pass2_v2_qchain.jsonl

Arm 4 (cross-attn + qcchain) with v2 (null-mix) checkpoint:

    CUDA_VISIBLE_DEVICES=1 LLADA_FAILURE_DIM=4096 \\
    python -m scripts.k_rollout_pass2 \\
        --mode conditioned \\
        --arm_name v2_qcchain \\
        --checkpoint ./checkpoints/xattn_qcchain_v2/step_05000_final.pt \\
        --text_format qcchain \\
        --critiques  ./results/k_rollout/critiques.jsonl \\
        --output     ./results/k_rollout/pass2_v2_qcchain.jsonl

Arm 5 (prepended text, base LLaDA):

    CUDA_VISIBLE_DEVICES=2 python -m scripts.k_rollout_pass2 \\
        --mode prepended \\
        --arm_name prepended \\
        --critiques ./results/k_rollout/critiques.jsonl \\
        --output    ./results/k_rollout/pass2_prepended.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time

import torch
from transformers import AutoModel, AutoTokenizer

from model import LLaDALastEncoder
from utils import (
    ConditionedModelWrapper,
    initialize_cross_attention,
    freeze_base_model,
    load_checkpoint,
)

sys.path.append(os.path.abspath("./LLaDA"))
from generate import generate


# ---------------------------------------------------------------------------
# Generation config — matches the baseline (T=0.5 for K-rollout)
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


# ---------------------------------------------------------------------------
# Answer extraction — must match baseline / adversarial scripts
# ---------------------------------------------------------------------------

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
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", required=True, choices=["conditioned", "prepended"])
    p.add_argument("--arm_name", required=True,
                   help="Short tag for this arm/checkpoint combination, "
                        "stored in each output record (e.g. 'v1_qchain', "
                        "'v2_qcchain', 'prepended').")
    p.add_argument("--critiques", required=True,
                   help="Critiques JSONL from k_rollout_critiques.py.")
    p.add_argument("--output", required=True,
                   help="Output JSONL for pass-2 generations.")
    # Conditioned mode
    p.add_argument("--checkpoint", default=None,
                   help="Cross-attention checkpoint (conditioned mode only).")
    p.add_argument("--text_format", default="qchain",
                   choices=["qchain", "qcchain"],
                   help="Encoder text format (conditioned mode only).")
    p.add_argument("--embedding_cache", default=None,
                   help="Optional precomputed embedding cache. K-rollout chains "
                        "are freshly-generated so will fall through to live "
                        "encoding regardless; a cache mostly speeds up reruns.")
    # Both modes
    p.add_argument("--model_path", default="./model/llada-8b-instruct")
    p.add_argument("--device", default="cuda")
    p.add_argument("--n_limit", type=int, default=-1,
                   help="If > 0, process only the first N pending records.")
    p.add_argument("--base_seed", type=int, default=42,
                   help="Pass-2 seed = base_seed * 1000003 + global_problem_idx. "
                        "Deterministic per problem.")
    return p.parse_args()


# ---------------------------------------------------------------------------
# IO helpers
# ---------------------------------------------------------------------------

def load_critiques(path: str) -> list[dict]:
    out = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    out.sort(key=lambda r: r["global_problem_idx"])
    return out


def load_existing_outputs(path: str) -> set[int]:
    done: set[int] = set()
    if not os.path.exists(path):
        return done
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                done.add(rec["global_problem_idx"])
            except (json.JSONDecodeError, KeyError):
                continue
    return done


# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------

# Arm 5 prepended-text prompt format — LOCKED. Do not modify mid-experiment.
PREPENDED_PROMPT_TEMPLATE = (
    "{question}\n\n"
    "Previous attempt (incorrect):\n"
    "{failed_chain}\n\n"
    "Critique of previous attempt:\n"
    "{critique}\n\n"
    "Reconsider the problem, taking the critique into account, "
    "and produce a correct solution."
)


def build_prompt(tokenizer, question: str, mode: str,
                 failed_chain: str = "", critique: str = "") -> str:
    if mode == "prepended":
        user_msg = PREPENDED_PROMPT_TEMPLATE.format(
            question=question, failed_chain=failed_chain, critique=critique,
        )
    else:
        user_msg = question
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": user_msg}],
        add_generation_prompt=True, tokenize=False,
    )


# ---------------------------------------------------------------------------
# Generation wrappers
# ---------------------------------------------------------------------------

@torch.no_grad()
def gen_prepended(model, tokenizer, question, failed_chain, critique,
                  device, seed):
    prompt = build_prompt(tokenizer, question, "prepended",
                          failed_chain=failed_chain, critique=critique)
    enc = tokenizer([prompt], add_special_tokens=False,
                    padding=True, return_tensors="pt")
    input_ids = enc["input_ids"].to(device)
    attn_mask = enc["attention_mask"].to(device)

    torch.manual_seed(seed)
    out = generate(model, input_ids, attn_mask, **GEN_CONFIG)
    return tokenizer.decode(out[0, input_ids.shape[1]:], skip_special_tokens=True)


@torch.no_grad()
def gen_conditioned(model, tokenizer, encoder,
                    question, failed_chain, critique, text_format,
                    device, seed):
    # Encode the failed chain (+ critique for qcchain).
    if text_format == "qcchain":
        embs, mask = encoder.encode_batch(
            [failed_chain], questions=[question], critiques=[critique],
            device=device,
        )
    else:
        embs, mask = encoder.encode_batch(
            [failed_chain], questions=[question], device=device,
        )
    bias = LLaDALastEncoder.make_attn_bias(mask, dtype=torch.bfloat16).to(device)
    wrapper = ConditionedModelWrapper(model, embs, bias)

    prompt = build_prompt(tokenizer, question, "conditioned")
    enc = tokenizer([prompt], add_special_tokens=False,
                    padding=True, return_tensors="pt")
    input_ids = enc["input_ids"].to(device)
    attn_mask = enc["attention_mask"].to(device)

    torch.manual_seed(seed)
    out = generate(wrapper, input_ids, attn_mask, **GEN_CONFIG)
    return tokenizer.decode(out[0, input_ids.shape[1]:], skip_special_tokens=True)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    device = torch.device(args.device)

    # ── Sanity ─────────────────────────────────────────────────────────────
    if args.mode == "conditioned":
        assert args.checkpoint, "--checkpoint required in conditioned mode"
        if os.environ.get("LLADA_FAILURE_DIM") != "4096":
            print("WARNING: LLADA_FAILURE_DIM env var is not '4096'. The "
                  "conditioned arm requires the 4096-dim cross-attention "
                  "shape. Falling through to default 384 may produce a "
                  "shape mismatch when loading the checkpoint.")

    # ── Load critique cache ────────────────────────────────────────────────
    critiques = load_critiques(args.critiques)
    print(f"Loaded {len(critiques)} critiques from {args.critiques}")

    # ── Resume ─────────────────────────────────────────────────────────────
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    done = load_existing_outputs(args.output)
    print(f"  {len(done)} already in {args.output} — will skip")

    todo = [c for c in critiques if c["global_problem_idx"] not in done]
    if args.n_limit > 0:
        todo = todo[:args.n_limit]
    print(f"  {len(todo)} records to process")
    if not todo:
        print("Nothing to do.")
        return

    # ── Load LLaDA ─────────────────────────────────────────────────────────
    print(f"Loading LLaDA from {args.model_path} …")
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

    # Ensure cross-attn layers are bf16 (matters for either mode — in prepended
    # mode we pass failure_embeddings=None which short-circuits, but the
    # ConditionedModelWrapper path in conditioned mode hits these layers).
    for name, module in model.named_modules():
        if "failure_cross_attn" in name:
            module.to(dtype=torch.bfloat16)

    # ── Mode-specific setup ────────────────────────────────────────────────
    encoder = None
    if args.mode == "conditioned":
        initialize_cross_attention(model)  # re-init in case from_pretrained zeroed
        freeze_base_model(model)
        print(f"Loading checkpoint: {args.checkpoint}")
        load_checkpoint(args.checkpoint, model)

        encoder = LLaDALastEncoder(
            cache_path=args.embedding_cache,  # may be None → live-only
            llada_model=model,
            llada_tokenizer=tokenizer,
            text_format=args.text_format,
        )
    else:
        # Prepended mode — base LLaDA only. Cross-attn is no-op (failure_embeddings=None).
        # Don't load any checkpoint. Don't initialize cross-attn (it's irrelevant).
        pass

    # ── Stream-append output ───────────────────────────────────────────────
    out_f = open(args.output, "a")
    t_start = time.time()
    n_correct = 0
    n_done = 0

    for rec in todo:
        idx = rec["global_problem_idx"]
        seed = args.base_seed * 1000003 + idx

        try:
            if args.mode == "conditioned":
                pass2 = gen_conditioned(
                    model, tokenizer, encoder,
                    rec["question"], rec["pass1_chain"], rec["critique"],
                    args.text_format, device, seed,
                )
            else:
                pass2 = gen_prepended(
                    model, tokenizer,
                    rec["question"], rec["pass1_chain"], rec["critique"],
                    device, seed,
                )
        except Exception as e:
            # Record the failure but keep going — don't lose the rest of the run
            print(f"  ERROR on idx={idx}: {e}")
            out_rec = {
                "global_problem_idx": idx,
                "arm":                args.arm_name,
                "question":           rec["question"],
                "expected":           rec["expected"],
                "pass1_predicted":    rec["pass1_predicted"],
                "pass1_chain":        rec["pass1_chain"],
                "critique":           rec["critique"],
                "pass2_output":       None,
                "pass2_predicted":    None,
                "pass2_correct":      False,
                "error":              str(e),
            }
            out_f.write(json.dumps(out_rec) + "\n")
            out_f.flush()
            continue

        pred = extract_predicted_answer(pass2)
        correct = (pred is not None and pred == rec["expected"])

        out_rec = {
            "global_problem_idx": idx,
            "arm":                args.arm_name,
            "question":           rec["question"],
            "expected":           rec["expected"],
            "pass1_predicted":    rec["pass1_predicted"],
            "pass1_chain":        rec["pass1_chain"],
            "critique":           rec["critique"],
            "pass2_output":       pass2,
            "pass2_predicted":    pred,
            "pass2_correct":      correct,
        }
        out_f.write(json.dumps(out_rec) + "\n")
        out_f.flush()

        n_done += 1
        if correct:
            n_correct += 1

        elapsed = time.time() - t_start
        rate    = n_done / max(elapsed, 1e-6)
        eta     = (len(todo) - n_done) / max(rate, 1e-6)
        mark    = "✓" if correct else "✗"
        print(f"  [{n_done:>3}/{len(todo)}] idx={idx:<4}  "
              f"expected={rec['expected']}  pred={pred}  {mark}  "
              f"recovery={n_correct/n_done:.1%}  "
              f"rate={rate:.2f}/s  eta={eta/60:.1f}min")

    out_f.close()
    if encoder is not None:
        print(f"Encoder stats: {encoder.stats()}")
    print(f"\n{'='*68}")
    print(f"Arm '{args.arm_name}' pass-2 done.")
    print(f"  Recovery on pass-1 failures: {n_correct}/{n_done} = "
          f"{n_correct/max(n_done,1):.1%}")
    print(f"  Output → {args.output}")
    print(f"{'='*68}")


if __name__ == "__main__":
    main()