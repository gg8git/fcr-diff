"""
precompute_llada_embeddings.py — pre-compute LLaDA-8B last-token hidden state
embeddings for all unique (question, chain[, critique]) tuples in a data file.

Why pre-compute?
----------------
During training, the cross-attention is being learned on top of a FROZEN base
LLaDA. The encoding of any given (q, chain[, critique]) is deterministic and
identical at every epoch. Computing it once up front saves ~one LLaDA forward
pass per training step (roughly halves wall-clock).

It also sidesteps a subtle correctness issue: if you encoded inline during
training, the encoder forward would happen in `model.train()` mode which
keeps base-model dropout active, making embeddings stochastic and adding
noise to the cross-attention's learning signal.

Text formats
------------
qchain  : "Question: {q}\\n\\nSolution: {chain}"
qcchain : "Question: {q}\\n\\nCritique: {crit}\\n\\nSolution: {chain}"

qcchain reads critiques from the data record's `critique_text_failure` and
`critique_text_correct` fields (one per encoded chain — failed chains get
the failure critique, correct chains get the correct critique).

Inputs
------
A JSONL file with one record per line. Required fields:
    question         : str
    failed_chain     : str
    correct_chain    : str   (used iff --include_correct)
For qcchain, also required:
    critique_text_failure : str (for failed_chain encoding)
    critique_text_correct : str (for correct_chain encoding, iff --include_correct)

Output
------
A single `.pt` file containing a dict:
    {
        "embeddings":  {<key>: torch.Tensor(4096,) ...},
        "dim":         4096,
        "n_chains":    int,
        "text_format": "qchain" | "qcchain",
        "extraction":  "last_token_hidden_state_layer_-1",
        "model_path":  str,
    }
where <key> is the same 16-char hash chain_key() uses everywhere else.

Usage
-----
qchain training cache:

    python -m scripts.precompute_llada_embeddings \\
        --data ./data/gsm8k/mixed_training/triples_critiques_clean.jsonl \\
        --output ./data/gsm8k/mixed_training/llada_last_embeddings_qchain.pt \\
        --text_format qchain --include_correct

qcchain training cache:

    python -m scripts.precompute_llada_embeddings \\
        --data ./data/gsm8k/mixed_training/triples_critiques_clean.jsonl \\
        --output ./data/gsm8k/mixed_training/llada_last_embeddings_qcchain.pt \\
        --text_format qcchain --include_correct

Adversarial-check val-of-train cache (qchain only — no critique needed):

    python -m scripts.precompute_llada_embeddings \\
        --data ./data/gsm8k/mixed_training/triples_critiques_clean.jsonl \\
        --output ./data/gsm8k/mixed_training/llada_last_embeddings_qchain.pt \\
        --text_format qchain --include_correct
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer

# Use the shared helpers so cache keys match training/inference exactly.
from model.failure_encoder import chain_key, build_encoder_text


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True,
                   help="Input JSONL with question, failed_chain, "
                        "and (optionally) correct_chain fields.")
    p.add_argument("--output", required=True,
                   help="Output .pt file path.")
    p.add_argument("--model_path", default="./model/llada-8b-instruct")
    p.add_argument("--text_format", default="qchain",
                   choices=["qchain", "qcchain"],
                   help="qchain: encode 'Question: q\\n\\nSolution: chain'. "
                        "qcchain: encode 'Question: q\\n\\nCritique: c\\n\\nSolution: chain'.")
    p.add_argument("--include_correct", action="store_true",
                   help="Also embed correct_chain. Required for adversarial "
                        "check (correct-as-fake-failure) and for null-mix "
                        "training (correct-as-preserve-conditioning).")
    p.add_argument("--device", default="cuda")
    p.add_argument("--max_length", type=int, default=2048)
    p.add_argument("--dtype", default="bfloat16",
                   choices=["bfloat16", "float16", "float32"])
    p.add_argument("--filter_llada_only", action="store_true",
                   help="Only encode records with target_source=='llada'.")
    p.add_argument("--resume", action="store_true",
                   help="If output .pt exists, load it and only encode missing keys.")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Pair collection
# ---------------------------------------------------------------------------

def collect_pairs(data_path: str, text_format: str,
                  include_correct: bool, filter_llada_only: bool) -> dict:
    """
    Walk the data file and collect unique (key, args) pairs to encode.

    Returns: dict mapping chain_key → (question, chain, critique_or_None).
    The order of insertion is preserved so progress logs are stable.
    """
    pairs: dict[str, tuple[str, str, "str | None"]] = {}
    n_records = 0
    with open(data_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if filter_llada_only and rec.get("target_source") != "llada":
                continue
            n_records += 1
            q = rec["question"]

            # Failed chain field varies between training/test files.
            failed = rec.get("failed_chain") or rec.get("llada_output", "")
            if failed:
                if text_format == "qcchain":
                    crit_f = rec.get("critique_text_failure", "") or ""
                    pairs[chain_key(q, failed, crit_f)] = (q, failed, crit_f)
                else:
                    pairs[chain_key(q, failed)] = (q, failed, None)

            if include_correct:
                correct = rec.get("correct_chain", "")
                if correct:
                    # Strip GSM8K calculator annotations to match training format.
                    correct_clean = re.sub(r"<<[^>]+>>", "", correct).strip()
                    if correct_clean:
                        if text_format == "qcchain":
                            crit_c = rec.get("critique_text_correct", "") or ""
                            pairs[chain_key(q, correct_clean, crit_c)] = (
                                q, correct_clean, crit_c)
                        else:
                            pairs[chain_key(q, correct_clean)] = (
                                q, correct_clean, None)

    print(f"Read {n_records} records → {len(pairs)} unique tuples to encode "
          f"(text_format={text_format}, include_correct={include_correct})")
    return pairs


# ---------------------------------------------------------------------------
# Encoding
# ---------------------------------------------------------------------------

@torch.no_grad()
def encode_one(model, tokenizer, question: str, chain: str,
               critique, max_length: int, device) -> torch.Tensor:
    """Run one LLaDA forward pass, return last-token hidden state (4096,)."""
    text = build_encoder_text(question, chain, critique)
    enc = tokenizer(
        text, return_tensors="pt",
        truncation=True, max_length=max_length,
        add_special_tokens=False,
    ).to(device)

    out = model(
        input_ids=enc["input_ids"],
        attention_mask=enc["attention_mask"],
        output_hidden_states=True,
        return_dict=True,
        failure_embeddings=None,  # cross-attention is no-op
    )
    h = out.hidden_states[-1]                              # (1, T, 4096)
    valid_len = int(enc["attention_mask"].sum().item())
    last_idx = max(0, valid_len - 1)
    return h[0, last_idx, :].float().cpu()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    out_path = Path(args.output)

    # ── Load existing cache if resuming ──────────────────────────────────
    embeddings: dict[str, torch.Tensor] = {}
    if args.resume and out_path.exists():
        existing = torch.load(out_path, map_location="cpu", weights_only=False)
        existing_fmt = existing.get("text_format", "qchain")
        assert existing_fmt == args.text_format, (
            f"Resume mismatch: existing cache is {existing_fmt}, "
            f"requested {args.text_format}. Refusing to mix formats."
        )
        embeddings = existing["embeddings"]
        print(f"Resume: loaded {len(embeddings)} existing embeddings.")

    # ── Collect unique pairs to encode ───────────────────────────────────
    pairs = collect_pairs(
        args.data, args.text_format, args.include_correct,
        args.filter_llada_only,
    )
    todo_keys = [k for k in pairs if k not in embeddings]
    if not todo_keys:
        print("All keys already in cache. Writing pass-through and exiting.")
    else:
        print(f"  {len(todo_keys)} new keys to encode "
              f"({len(pairs) - len(todo_keys)} already cached)")

    if todo_keys:
        # ── Load model ───────────────────────────────────────────────────
        dtype_map = {"bfloat16": torch.bfloat16,
                     "float16":  torch.float16,
                     "float32":  torch.float32}
        print(f"Loading LLaDA from {args.model_path} (dtype={args.dtype}) …")
        model = AutoModel.from_pretrained(
            args.model_path,
            trust_remote_code=True,
            torch_dtype=dtype_map[args.dtype],
        ).to(args.device).eval()
        tokenizer = AutoTokenizer.from_pretrained(
            args.model_path, trust_remote_code=True,
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        # ── Encode loop, with periodic checkpointing ─────────────────────
        t0 = time.time()
        save_every = 200  # checkpoint cache to disk every N new encodings
        for i, key in enumerate(todo_keys):
            q, chain, crit = pairs[key]
            emb = encode_one(model, tokenizer, q, chain, crit,
                             args.max_length, args.device)
            embeddings[key] = emb

            # Periodic save so a crash doesn't lose work
            if (i + 1) % save_every == 0 or i + 1 == len(todo_keys):
                out_path.parent.mkdir(parents=True, exist_ok=True)
                payload = {
                    "embeddings":  embeddings,
                    "dim":         4096,
                    "n_chains":    len(embeddings),
                    "text_format": args.text_format,
                    "extraction":  "last_token_hidden_state_layer_-1",
                    "model_path":  args.model_path,
                }
                torch.save(payload, out_path)
                elapsed = time.time() - t0
                rate = (i + 1) / max(elapsed, 1e-6)
                eta = (len(todo_keys) - i - 1) / max(rate, 1e-6)
                print(f"  [{i+1:>5}/{len(todo_keys)}]  "
                      f"({rate:.1f} chains/s, ETA {eta:.0f}s)  "
                      f"checkpoint → {out_path}")

    # ── Final save (covers the "nothing to do" branch too) ───────────────
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "embeddings":  embeddings,
        "dim":         4096,
        "n_chains":    len(embeddings),
        "text_format": args.text_format,
        "extraction":  "last_token_hidden_state_layer_-1",
        "model_path":  args.model_path,
    }
    torch.save(payload, out_path)
    print(f"\nSaved {len(embeddings)} embeddings (dim 4096, "
          f"text_format={args.text_format}) → {out_path}")


if __name__ == "__main__":
    main()