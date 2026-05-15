"""
train.py
Full training loop for failure-conditioned LLaDA cross-attention layers.

Usage
-----
qchain v2 (null-mix retrain on qchain encoder):

    python scripts/train.py \\
        --data            ./data/gsm8k/mixed_training/triples_critiques_clean.jsonl \\
        --run_name        xattn_qchain_v2 \\
        --max_steps       5000 \\
        --encoder_type    llada_last \\
        --text_format     qchain \\
        --embedding_cache ./data/gsm8k/mixed_training/llada_last_embeddings_qchain.pt \\
        --null_conditioning_prob 0.5

qcchain v2 (null-mix retrain on qcchain encoder):

    python scripts/train.py \\
        --data            ./data/gsm8k/mixed_training/triples_critiques_clean.jsonl \\
        --run_name        xattn_qcchain_v2 \\
        --max_steps       5000 \\
        --encoder_type    llada_last \\
        --text_format     qcchain \\
        --embedding_cache ./data/gsm8k/mixed_training/llada_last_embeddings_qcchain.pt \\
        --null_conditioning_prob 0.5

Resume from checkpoint:
    python scripts/train.py ... --resume ./checkpoints/.../step_1000.pt
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoTokenizer

from model import FailureEncoder, LLaDALastEncoder
from utils import (
    initialize_cross_attention,
    FailureConditionedDataset,
    build_lr_scheduler,
    compute_mdm_loss,
    freeze_base_model,
    get_trainable_params,
    load_checkpoint,
    make_collate_fn,
    save_checkpoint,
)


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data",       required=True,
                   help="Path to triples.jsonl (with critiques for qcchain)")
    p.add_argument("--model_path", type=str, default="./model/llada-8b-instruct")
    p.add_argument("--ckpt_dir",   default="./checkpoints",
                   help="Directory for checkpoint files")
    p.add_argument("--run_name",   type=str, required=True,
                   help="Subdirectory under --ckpt_dir for this run's checkpoints")
    p.add_argument("--resume",     default=None,
                   help="Path to a checkpoint file to resume from")
    p.add_argument("--max_steps",  type=int,   default=5000)
    p.add_argument("--batch_size", type=int,   default=2)
    p.add_argument("--grad_accum", type=int,   default=8)
    p.add_argument("--lr",         type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--warmup_steps", type=int,  default=100)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--save_every", type=int,   default=500)
    p.add_argument("--eval_every", type=int,   default=200)
    p.add_argument("--log_every",  type=int,   default=10)
    p.add_argument("--device",     default="cuda")
    p.add_argument("--val_fraction", type=float, default=0.1)
    p.add_argument("--encoder_type", choices=["minilm", "llada_last"],
                   default="minilm")
    p.add_argument("--embedding_cache", default=None,
                   help="Required for --encoder_type=llada_last. Path to "
                        "precomputed embeddings .pt from "
                        "precompute_llada_embeddings.py")
    p.add_argument("--text_format", default="qchain",
                   choices=["qchain", "qcchain"],
                   help="Encoder text format. qcchain includes critique in "
                        "the encoded text and requires critique fields in the "
                        "training data + a matching qcchain embedding cache.")
    p.add_argument("--null_conditioning_prob", type=float, default=0.0,
                   help="P(substitute correct_chain for failed_chain as "
                        "conditioning). Target stays correct_chain. Trains "
                        "the cross-attention to discriminate preserve vs "
                        "deviate. 0.5 is the suggested value.")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args   = parse_args()
    device = torch.device(args.device)

    run_dir = os.path.join(args.ckpt_dir, args.run_name)
    os.makedirs(run_dir, exist_ok=True)
    log_path = os.path.join(run_dir, "train_log.jsonl")

    # Persist config alongside checkpoints for reproducibility / writeup
    config_path = os.path.join(run_dir, "config.json")
    with open(config_path, "w") as cf:
        json.dump(vars(args), cf, indent=2)
    print(f"Config → {config_path}")

    # ── Sanity checks ──────────────────────────────────────────────────────
    if args.encoder_type == "llada_last":
        assert args.embedding_cache, \
            "--embedding_cache required for --encoder_type=llada_last"
        # Friendly nudge: env var must be set so cross-attn K/V are 4096-d
        if os.environ.get("LLADA_FAILURE_DIM") != "4096":
            print("WARNING: --encoder_type=llada_last expects "
                  "LLADA_FAILURE_DIM=4096; current value is "
                  f"'{os.environ.get('LLADA_FAILURE_DIM', '<unset>')}'. "
                  "If unset, modeling_llada.py defaults to 384 and the "
                  "K/V projections will be the wrong shape.")

    if args.text_format == "qcchain":
        assert args.encoder_type == "llada_last", \
            "qcchain text format only supported by --encoder_type=llada_last"

    # ── Model ──────────────────────────────────────────────────────────────
    print("Loading LLaDA-8B-Instruct …")
    model = AutoModel.from_pretrained(
        args.model_path,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
    ).to(device)

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path, trust_remote_code=True
    )
    if tokenizer.padding_side != "left":
        tokenizer.padding_side = "left"
    assert tokenizer.pad_token_id != 126336

    # Cast new cross-attention layers to bfloat16 to match base model
    for name, module in model.named_modules():
        if "failure_cross_attn" in name:
            module.to(dtype=torch.bfloat16)

    initialize_cross_attention(model)

    print("Freezing base model …")
    freeze_base_model(model)

    # ── Failure encoder ────────────────────────────────────────────────────
    if args.encoder_type == "minilm":
        failure_encoder = FailureEncoder(device="cpu")
    elif args.encoder_type == "llada_last":
        failure_encoder = LLaDALastEncoder(
            cache_path=args.embedding_cache,
            text_format=args.text_format,
        )

    # ── Data ───────────────────────────────────────────────────────────────
    train_ds = FailureConditionedDataset(
        args.data, split="train", val_fraction=args.val_fraction
    )
    val_ds = FailureConditionedDataset(
        args.data, split="val", val_fraction=args.val_fraction
    )

    collate = make_collate_fn(
        tokenizer, failure_encoder,
        text_format=args.text_format,
        null_conditioning_prob=args.null_conditioning_prob,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate,
        num_workers=0,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate,
        num_workers=0,
    )

    # ── Optimizer ──────────────────────────────────────────────────────────
    trainable = get_trainable_params(model)
    decay_params    = [p for p in trainable if p.dim() >= 2]
    no_decay_params = [p for p in trainable if p.dim() <  2]

    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params,    "weight_decay": args.weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=args.lr,
        betas=(0.9, 0.95),
        eps=1e-8,
    )

    scheduler = build_lr_scheduler(optimizer, args.warmup_steps, args.max_steps)

    # ── Resume ─────────────────────────────────────────────────────────────
    start_step = 0
    if args.resume and os.path.isfile(args.resume):
        print(f"Resuming from {args.resume} …")
        start_step, _ = load_checkpoint(args.resume, model, optimizer, scheduler)

    # ── Training loop ──────────────────────────────────────────────────────
    model.train()

    step            = start_step
    accum_loss      = 0.0
    accum_n_masked  = 0
    accum_steps     = 0
    accum_null_mix  = 0
    t0              = time.time()

    def infinite_loader(loader):
        while True:
            yield from loader

    optimizer.zero_grad()

    for batch in infinite_loader(train_loader):
        if step >= args.max_steps:
            break
        if batch is None:
            continue

        # Track null-mix rate for sanity logging
        if "was_null_mix" in batch:
            accum_null_mix += sum(batch["was_null_mix"])

        loss, n_masked = compute_mdm_loss(model, batch, device)

        (loss / args.grad_accum).backward()

        accum_loss     += loss.item()
        accum_n_masked += n_masked
        accum_steps    += 1

        if accum_steps % args.grad_accum == 0:
            grad_norm = torch.nn.utils.clip_grad_norm_(
                get_trainable_params(model), args.max_grad_norm
            )

            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            step += 1

            avg_loss = accum_loss / args.grad_accum

            if torch.isnan(loss):
                print("ERROR: NaN loss detected. Saving emergency checkpoint.")
                save_checkpoint(
                    os.path.join(run_dir, "nan_emergency.pt"),
                    step, model, optimizer, scheduler, {"loss": float("nan")},
                )
                sys.exit(1)

            if step % args.log_every == 0:
                elapsed  = time.time() - t0
                lr_now   = scheduler.get_last_lr()[0]
                mem_gb   = torch.cuda.max_memory_allocated(device) / 1e9
                # Effective batch size = batch_size * grad_accum;
                # null_mix_rate is the fraction of records in the last
                # grad_accum micro-batches that used correct-chain conditioning.
                null_mix_rate = (
                    accum_null_mix
                    / max(1, args.batch_size * args.grad_accum)
                )

                log_entry = {
                    "step":       step,
                    "loss":       round(avg_loss, 4),
                    "grad_norm":  round(grad_norm.item(), 4),
                    "lr":         f"{lr_now:.2e}",
                    "n_masked":   accum_n_masked,
                    "null_mix_rate": round(null_mix_rate, 3),
                    "mem_gb":     round(mem_gb, 2),
                    "elapsed_s":  round(elapsed, 1),
                }
                print(
                    f"step {step:>5} | loss {avg_loss:.4f} | "
                    f"grad_norm {grad_norm:.3f} | lr {lr_now:.2e} | "
                    f"null_mix {null_mix_rate:.2f} | mem {mem_gb:.1f}GB"
                )
                with open(log_path, "a") as lf:
                    lf.write(json.dumps(log_entry) + "\n")

            accum_loss     = 0.0
            accum_n_masked = 0
            accum_null_mix = 0

            if step % args.eval_every == 0:
                val_loss = _run_validation(model, val_loader, device, max_batches=20)
                print(f"  [val] step {step} | val_loss {val_loss:.4f}")
                with open(log_path, "a") as lf:
                    lf.write(json.dumps({"step": step, "val_loss": round(val_loss, 4)}) + "\n")
                model.train()

            if step % args.save_every == 0:
                ckpt_path = os.path.join(run_dir, f"step_{step:05d}.pt")
                save_checkpoint(
                    ckpt_path, step, model, optimizer, scheduler,
                    {"loss": avg_loss},
                )

    final_path = os.path.join(run_dir, f"step_{step:05d}_final.pt")
    save_checkpoint(final_path, step, model, optimizer, scheduler, {})
    print(f"\nTraining complete. Final checkpoint → {final_path}")


@torch.no_grad()
def _run_validation(model, val_loader, device, max_batches: int = 20) -> float:
    model.eval()
    total_loss = 0.0
    n_batches  = 0
    for batch in val_loader:
        if batch is None or n_batches >= max_batches:
            break
        loss, _ = compute_mdm_loss(model, batch, device)
        total_loss += loss.item()
        n_batches  += 1
    return total_loss / max(1, n_batches)


if __name__ == "__main__":
    main()