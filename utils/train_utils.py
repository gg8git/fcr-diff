"""
training_utils.py
Shared utilities used by train.py, smoke_test.py, and experiment_2_2.py.
"""

from __future__ import annotations

import json
import math
import os
import random
import re
import sys
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset

from model import FailureEncoder  # noqa: E402

MASK_TOKEN_ID = 126336  # LLaDA [MASK] token — from generate.py


# ---------------------------------------------------------------------------
# Cross attention init
# ---------------------------------------------------------------------------

def initialize_cross_attention(model, std: float = 0.02) -> None:
    """
    Explicitly re-initialise the failure cross-attention weights after
    from_pretrained.  HuggingFace zeros these despite our custom
    _init_weights override; we restore the intended initialisation here.

    Q, K, V get normal(std=0.02).
    o_proj stays at zero — this is the identity-at-init invariant.
    cross_attn_norm weight gets 1.0.
    """
    n_modules = 0
    for name, module in model.named_modules():
        if name.endswith("failure_cross_attn"):
            nn.init.normal_(module.q_proj.weight, mean=0.0, std=std)
            nn.init.normal_(module.k_proj.weight, mean=0.0, std=std)
            nn.init.normal_(module.v_proj.weight, mean=0.0, std=std)
            nn.init.zeros_(module.o_proj.weight)
            if module.o_proj.bias is not None:
                nn.init.zeros_(module.o_proj.bias)
            if hasattr(module, "cross_attn_norm"):
                nn.init.ones_(module.cross_attn_norm.weight)
            n_modules += 1
    print(f"  Re-initialised {n_modules} failure_cross_attn modules")


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class FailureConditionedDataset(Dataset):
    """
    Loads (question, failed_chain, correct_chain[, critique_*]) records from
    a JSONL file and splits them deterministically into train and val.
    """

    def __init__(
        self,
        jsonl_path: str,
        split: str = "train",
        val_fraction: float = 0.1,
        seed: int = 42,
    ):
        records: list[dict] = []
        with open(jsonl_path) as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        records.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue

        # Deterministic shuffle then split
        rng = random.Random(seed)
        rng.shuffle(records)
        n_val = max(1, int(len(records) * val_fraction))

        self.records = records[:n_val] if split == "val" else records[n_val:]
        print(f"[{split}] {len(self.records):,} records loaded from {jsonl_path}")

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict:
        return self.records[idx]


# ---------------------------------------------------------------------------
# Collate function
# ---------------------------------------------------------------------------

def make_collate_fn(
    tokenizer,
    failure_encoder,
    max_prompt_len: int = 192,
    max_gen_len: int = 256,
    text_format: Literal["qchain", "qcchain"] = "qchain",
    null_conditioning_prob: float = 0.0,
    null_mix_seed: int = 1234,
):
    """
    Build a collate_fn closed over tokenizer and failure_encoder.

    Parameters
    ----------
    text_format
        "qchain"  → encoder sees (question, chain).
        "qcchain" → encoder sees (question, critique, chain).
                    The collate function will use critique_text_failure when
                    conditioning on the failed chain, and critique_text_correct
                    when conditioning on the correct chain (null-mix path).
    null_conditioning_prob
        Probability ∈ [0, 1] that a given record is built with the CORRECT
        chain as conditioning instead of the failed chain. The target stays
        correct_chain in both cases. This teaches the model to discriminate
        "preserve this conditioning" (correct → correct) from "deviate from
        this conditioning" (failed → correct). At 0.0, training behavior
        matches the legacy (deviate-only) objective.
    null_mix_seed
        Seed for the per-record substitution RNG. The collate function uses
        a stable RNG so that the same record gets the same substitution
        decision across epochs — important for cache hit rates.

    Each batch item produces:
        input_ids       (L,)   — full sequence, answer positions may be [MASK]
        labels          (L,)   — -100 for prompt/padding, token_id for answer
        attention_mask  (L,)
        failure_embeddings (T_f, D)   — encoder output
        failure_mask    (T_f,) bool   — True = padding block
        was_null_mix    bool          — for logging
    """
    null_rng = random.Random(null_mix_seed)

    def collate_fn(batch: list[dict]):
        ids_list:    list[list[int]] = []
        labels_list: list[list[int]] = []
        conditioning_chains: list[str] = []
        conditioning_critiques: list[str] = []
        questions:     list[str] = []
        null_mix_flags: list[bool] = []

        for rec in batch:
            question      = rec["question"]
            failed_chain  = rec["failed_chain"]
            # Strip GSM8K calculator annotations <<...>> — LLaDA wasn't
            # trained to produce them.
            correct_chain = re.sub(r"<<[^>]+>>", "", rec["correct_chain"]).strip()

            # Decide conditioning: failed (deviate) or correct (preserve).
            use_null_mix = (null_conditioning_prob > 0.0
                            and null_rng.random() < null_conditioning_prob)

            if use_null_mix:
                cond_chain = correct_chain
                cond_critique = rec.get("critique_text_correct", "") or ""
            else:
                cond_chain = failed_chain
                cond_critique = rec.get("critique_text_failure", "") or ""

            # Tokenize prompt and answer for the MDM objective.
            # Target is always correct_chain regardless of conditioning choice.
            prompt_text = tokenizer.apply_chat_template(
                [{"role": "user", "content": question}],
                add_generation_prompt=True,
                tokenize=False,
            )
            prompt_ids = tokenizer(
                prompt_text, add_special_tokens=False
            ).input_ids[:max_prompt_len]

            answer_ids = tokenizer(
                correct_chain, add_special_tokens=False
            ).input_ids[:max_gen_len]

            if not answer_ids:
                continue  # skip degenerate records

            full_ids    = prompt_ids + answer_ids
            full_labels = ([-100] * len(prompt_ids)) + list(answer_ids)

            ids_list.append(full_ids)
            labels_list.append(full_labels)
            conditioning_chains.append(cond_chain)
            conditioning_critiques.append(cond_critique)
            questions.append(question)
            null_mix_flags.append(use_null_mix)

        if not ids_list:
            return None

        # Right-pad to longest sequence in batch
        max_len = max(len(ids) for ids in ids_list)
        pad_id  = tokenizer.pad_token_id or 0

        padded_ids   = []
        padded_lbls  = []
        attn_masks   = []

        for ids, lbls in zip(ids_list, labels_list):
            pad = max_len - len(ids)
            padded_ids.append(ids  + [pad_id] * pad)
            padded_lbls.append(lbls + [-100]   * pad)
            attn_masks.append([1]  * len(ids) + [0] * pad)

        # Encode conditioning. LLaDALastEncoder accepts critiques kwarg;
        # legacy FailureEncoder ignores it via **_kwargs.
        if text_format == "qcchain":
            failure_embs, failure_mask = failure_encoder.encode_batch(
                conditioning_chains,
                questions=questions,
                critiques=conditioning_critiques,
                device="cpu",
            )
        else:
            failure_embs, failure_mask = failure_encoder.encode_batch(
                conditioning_chains,
                questions=questions,
                device="cpu",
            )

        return {
            "input_ids":          torch.tensor(padded_ids,  dtype=torch.long),
            "labels":             torch.tensor(padded_lbls, dtype=torch.long),
            "attention_mask":     torch.tensor(attn_masks,  dtype=torch.long),
            "failure_embeddings": failure_embs,   # (B, T_f, D)
            "failure_mask":       failure_mask,   # (B, T_f) bool
            "was_null_mix":       null_mix_flags, # for logging
        }

    return collate_fn


# ---------------------------------------------------------------------------
# MDM loss
# ---------------------------------------------------------------------------

def compute_mdm_loss(
    model,
    batch: dict,
    device: torch.device | str,
) -> tuple[torch.Tensor, int]:
    """
    Masked Diffusion Model training objective (LLaDA paper Eq. 7).

    Returns
    -------
    loss          : scalar Tensor (has grad)
    n_masked      : int — number of masked tokens in this batch (for logging)
    """
    input_ids      = batch["input_ids"].to(device)
    labels         = batch["labels"].to(device)
    attention_mask = batch["attention_mask"].to(device)
    failure_embs   = batch["failure_embeddings"].to(device)
    failure_bmask  = batch["failure_mask"].to(device)

    B, L = input_ids.shape

    failure_attn_bias = FailureEncoder.make_attn_bias(
        failure_bmask, dtype=torch.bfloat16
    ).to(device)  # (B, 1, 1, T_f)

    gen_positions = labels != -100   # (B, L)

    # Sample masking rate per sequence, clamp away from 0.
    t          = torch.rand(B, device=device).clamp(min=0.05)
    rand       = torch.rand(B, L, device=device)
    noise_mask = (rand < t.unsqueeze(1)) & gen_positions

    # Guarantee at least one masked token per sequence.
    for i in range(B):
        gen_idx = gen_positions[i].nonzero(as_tuple=False).squeeze(1)
        if gen_idx.numel() > 0 and not noise_mask[i].any():
            chosen = gen_idx[torch.randint(gen_idx.numel(), (1,)).item()]
            noise_mask[i, chosen] = True

    x_t = input_ids.clone()
    x_t[noise_mask] = MASK_TOKEN_ID

    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(
            input_ids=x_t,
            attention_mask=attention_mask,
            failure_embeddings=failure_embs,
            failure_attn_bias=failure_attn_bias,
        ).logits

    loss = F.cross_entropy(
        logits[noise_mask].float(),
        labels[noise_mask],
        reduction="mean",
    )

    return loss, int(noise_mask.sum().item())


# ---------------------------------------------------------------------------
# Parameter management
# ---------------------------------------------------------------------------

def freeze_base_model(model) -> int:
    n_trainable = 0
    n_frozen    = 0
    for name, param in model.named_parameters():
        if "failure_cross_attn" in name:
            param.requires_grad = True
            n_trainable += param.numel()
        else:
            param.requires_grad = False
            n_frozen += param.numel()

    print(f"  Frozen:    {n_frozen:>15,}")
    print(f"  Trainable: {n_trainable:>15,}")
    return n_trainable


def get_trainable_params(model) -> list:
    return [p for p in model.parameters() if p.requires_grad]


# ---------------------------------------------------------------------------
# LR scheduler
# ---------------------------------------------------------------------------

def build_lr_scheduler(optimizer, warmup_steps: int, total_steps: int):
    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step) / max(1, warmup_steps)
        progress = float(step - warmup_steps) / max(1, total_steps - warmup_steps)
        return max(0.1, 0.5 * (1.0 + math.cos(math.pi * progress)))

    from torch.optim.lr_scheduler import LambdaLR
    return LambdaLR(optimizer, lr_lambda)


# ---------------------------------------------------------------------------
# Checkpointing
# ---------------------------------------------------------------------------

def save_checkpoint(
    path: str,
    step: int,
    model,
    optimizer,
    scheduler,
    metrics: dict,
) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    trainable_state = {
        name: param.data.clone()
        for name, param in model.named_parameters()
        if param.requires_grad
    }
    torch.save(
        {
            "step":        step,
            "model_state": trainable_state,
            "optimizer":   optimizer.state_dict(),
            "scheduler":   scheduler.state_dict(),
            "metrics":     metrics,
        },
        path,
    )
    print(f"  Checkpoint → {path}  (step {step})")


def load_checkpoint(
    path: str,
    model,
    optimizer=None,
    scheduler=None,
) -> tuple[int, dict]:
    ckpt = torch.load(path, map_location="cpu")

    state = model.state_dict()
    state.update(ckpt["model_state"])
    model.load_state_dict(state)

    if optimizer  is not None and "optimizer"  in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
    if scheduler  is not None and "scheduler"  in ckpt:
        scheduler.load_state_dict(ckpt["scheduler"])

    print(f"  Checkpoint ← {path}  (step {ckpt['step']})")
    return ckpt["step"], ckpt.get("metrics", {})


# ---------------------------------------------------------------------------
# Conditioned generation wrapper for inference scripts
# ---------------------------------------------------------------------------

class ConditionedModelWrapper:
    """
    Wraps an LLaDA model to inject failure conditioning into every forward
    call. Pass an instance of this to generate() in place of the raw model.
    """

    def __init__(self, model, failure_embeddings, failure_attn_bias):
        self._model              = model
        self.failure_embeddings  = failure_embeddings
        self.failure_attn_bias   = failure_attn_bias

    def __call__(self, x, attention_mask=None):
        return self._model(
            input_ids=x,
            attention_mask=attention_mask,
            failure_embeddings=self.failure_embeddings,
            failure_attn_bias=self.failure_attn_bias,
        )

    def __getattr__(self, name):
        return getattr(self._model, name)

    @property
    def device(self):
        return self._model.device