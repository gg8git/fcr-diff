"""
train_contrastive_head.py — train a small MLP projection head on top of frozen
LLaDA embeddings (or any cached embedding) with a supervised contrastive
objective. Goal: push failure and correct chains apart in projected space,
improving the probe AUC over the raw frozen embedding.

Inputs:
  - A `.npz` file with `fail` and `corr` arrays of shape (N, D), produced by
    encoder_comparison_probe.py (e.g., `./probe_cache/llada_last__qchain.npz`).
  - The original records JSONL to recover group_ids by question.

Outputs:
  - Per-fold trained head checkpoints in `--ckpt_dir`.
  - A `results.json` with per-fold and mean AUC/paired-cos.
  - A "wrapped encoder" pickle (`<ckpt_dir>/wrapped_encoder.pt`) holding the
    weights of the best fold's head — what Phase 2 cross-attention will load.

Usage
-----
    python -m scripts.train_contrastive_head \
        --embedding_cache ./probe_cache/llada_last__qchain.npz \
        --data ./data/gsm8k/mixed_training/triples_critiques_clean.jsonl \
        --ckpt_dir ./contrastive_ckpts/llada_last_d256 \
        --output_dim 256
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--embedding_cache", required=True,
                   help="Path to .npz with `fail` and `corr` arrays "
                        "(produced by encoder_comparison_probe.py).")
    p.add_argument("--data", required=True,
                   help="Path to triples_critiques_clean.jsonl (for group IDs).")
    p.add_argument("--ckpt_dir", required=True,
                   help="Output directory for per-fold checkpoints + results.")

    p.add_argument("--hidden_dim", type=int, default=1024)
    p.add_argument("--output_dim", type=int, default=256)
    p.add_argument("--dropout",    type=float, default=0.1)

    p.add_argument("--lr",          type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--temperature", type=float, default=0.1)
    p.add_argument("--max_epochs",  type=int, default=200)
    p.add_argument("--patience",    type=int, default=20,
                   help="Early-stop after this many epochs without val AUC "
                        "improvement.")

    # Loss-shaping
    p.add_argument("--lambda_pair", type=float, default=0.5,
                   help="Weight on within-question pair-repulsion loss. "
                        "0 = pure SupCon. 0.5-1.0 explicitly pushes "
                        "same-question (failure, correct) pairs apart.")
    p.add_argument("--pair_margin", type=float, default=0.3,
                   help="Above this cosine similarity, paired same-question "
                        "pairs incur loss; below, no gradient.")

    # Regularization
    p.add_argument("--input_noise_std", type=float, default=0.0,
                   help="Std of Gaussian noise added to input embeddings "
                        "during training. Try 0.05-0.10 if overfitting.")

    p.add_argument("--n_folds", type=int, default=5)
    p.add_argument("--seed",    type=int, default=0)
    p.add_argument("--device",  default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Head
# ---------------------------------------------------------------------------

class ProjectionHead(nn.Module):
    """
    Small MLP that projects frozen input embeddings into a lower-dimensional
    space optimized for failure-vs-correct separability via supervised
    contrastive learning.

    Output is L2-normalized → vectors live on the unit hypersphere, which is
    the natural geometry for SupCon's cosine-similarity-based loss.
    """

    def __init__(self, input_dim: int, hidden_dim: int = 1024,
                 output_dim: int = 256, dropout: float = 0.1):
        super().__init__()
        self.input_dim  = input_dim
        self.output_dim = output_dim
        self.net = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.net(x)
        return F.normalize(z, p=2, dim=-1)


# ---------------------------------------------------------------------------
# Loss
# ---------------------------------------------------------------------------

def supcon_loss(z: torch.Tensor, labels: torch.Tensor,
                temperature: float = 0.1) -> torch.Tensor:
    """
    Supervised contrastive loss (Khosla et al. 2020, NeurIPS).

    For each anchor i, positives P(i) are all j != i with labels[j] == labels[i].
    Negatives are all j != i with labels[j] != labels[i].

    L_i = -1/|P(i)| * sum_{p in P(i)} log( exp(z_i.z_p / τ) / sum_{a != i} exp(z_i.z_a / τ) )

    Inputs
    ------
    z          : (N, D) — already L2-normalized
    labels     : (N,)   — integer class labels
    temperature: scalar — typically 0.05 to 0.5

    Returns the mean loss over anchors with at least one positive in the batch.
    """
    N = z.size(0)
    device = z.device

    # Pairwise similarities, scaled by temperature
    sim = z @ z.t() / temperature

    # Mask out self-similarity (anchor cannot be its own positive)
    self_mask = torch.eye(N, dtype=torch.bool, device=device)
    sim.masked_fill_(self_mask, float("-inf"))

    # Subtract max for numerical stability (logsumexp trick)
    sim = sim - sim.max(dim=1, keepdim=True).values.detach()

    # Mask of same-label pairs (excluding self)
    labels = labels.view(-1, 1)
    pos_mask = (labels == labels.t()) & (~self_mask)
    pos_mask_f = pos_mask.float()

    # Anchors with at least one positive in the batch
    has_pos = pos_mask_f.sum(dim=1) > 0
    if not has_pos.any():
        return torch.tensor(0.0, device=device, requires_grad=True)

    # log P(positive) = sim - logsumexp(all but self)
    exp_sim = torch.exp(sim) * (~self_mask).float()
    log_prob = sim - torch.log(exp_sim.sum(dim=1, keepdim=True).clamp(min=1e-12))

    # Average log-prob over positives, then average over anchors with positives
    mean_log_prob_pos = (pos_mask_f * log_prob).sum(dim=1) / pos_mask_f.sum(dim=1).clamp(min=1)
    loss = -mean_log_prob_pos[has_pos].mean()
    return loss


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def load_group_ids(data_path: str) -> np.ndarray:
    """
    Load records and produce group IDs (one int per question) in the SAME
    order the probe wrote embeddings, i.e. after filtering to target_source==llada.
    """
    records = []
    with open(data_path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    records = [r for r in records if r.get("target_source") == "llada"]
    q_to_id = {q: i for i, q in enumerate(
        sorted({r["question"] for r in records})
    )}
    return np.array([q_to_id[r["question"]] for r in records]), records


class PairedRecords(Dataset):
    """
    Each item yields (fail_emb, corr_emb, group_id). The collate function
    flattens (fail, corr) into a single batch tensor with labels.
    """
    def __init__(self, fail_embs: np.ndarray, corr_embs: np.ndarray,
                 group_ids: np.ndarray):
        assert len(fail_embs) == len(corr_embs) == len(group_ids)
        self.fail = torch.from_numpy(fail_embs).float()
        self.corr = torch.from_numpy(corr_embs).float()
        self.groups = group_ids

    def __len__(self) -> int:
        return len(self.fail)

    def __getitem__(self, idx: int) -> dict:
        return {
            "fail": self.fail[idx],
            "corr": self.corr[idx],
            "group": int(self.groups[idx]),
        }


def collate_paired(batch: list[dict]):
    """
    Return failures and corrects as separate batches so the trainer can
    apply per-position augmentation and compute both SupCon (over the
    concatenation) and pair-repulsion (over the same-index pairs).
    """
    fails = torch.stack([b["fail"] for b in batch])  # (B, D)
    corrs = torch.stack([b["corr"] for b in batch])  # (B, D)
    return fails, corrs


def pair_repulsion_loss(z_fail: torch.Tensor, z_corr: torch.Tensor,
                        margin: float = 0.3) -> torch.Tensor:
    """
    Explicit within-question repulsion. For each i, head(failure_i) and
    head(correct_i) should have cosine similarity below `margin`. Any pair
    above the margin contributes loss; below the margin, no gradient.

    z_fail, z_corr are already L2-normalized by the head, so the inner
    product IS the cosine similarity.
    """
    cos_sim = (z_fail * z_corr).sum(dim=-1)            # (B,)
    return F.relu(cos_sim - margin).mean()


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

@torch.no_grad()
def project_all(head: ProjectionHead, fail_embs: np.ndarray, corr_embs: np.ndarray,
                device) -> tuple[np.ndarray, np.ndarray]:
    head.eval()
    f = head(torch.from_numpy(fail_embs).float().to(device)).cpu().numpy()
    c = head(torch.from_numpy(corr_embs).float().to(device)).cpu().numpy()
    return f, c


def evaluate_fold(
    head: ProjectionHead,
    train_fail: np.ndarray, train_corr: np.ndarray,
    val_fail:   np.ndarray, val_corr:   np.ndarray,
    device,
) -> dict:
    """
    Linear probe trained on TRAIN projections, evaluated on VAL projections.
    This matches the encoder_comparison_probe's evaluation logic.
    """
    train_f, train_c = project_all(head, train_fail, train_corr, device)
    val_f,   val_c   = project_all(head, val_fail,   val_corr,   device)

    X_tr = np.vstack([train_f, train_c])
    y_tr = np.concatenate([np.ones(len(train_f)), np.zeros(len(train_c))])
    X_va = np.vstack([val_f, val_c])
    y_va = np.concatenate([np.ones(len(val_f)),   np.zeros(len(val_c))])

    scaler = StandardScaler().fit(X_tr)
    X_tr_s = scaler.transform(X_tr)
    X_va_s = scaler.transform(X_va)

    clf = LogisticRegression(max_iter=2000, C=1.0)
    clf.fit(X_tr_s, y_tr)
    scores = clf.predict_proba(X_va_s)[:, 1]
    val_auc = roc_auc_score(y_va, scores)

    # Paired cosine on val (output is already unit-norm)
    paired_cos = float(np.mean(np.sum(val_f * val_c, axis=1)))

    return {
        "val_auc": float(val_auc),
        "val_paired_cos": paired_cos,
        "n_val_pairs": int(len(val_fail)),
    }


def raw_baseline_auc(fail_embs, corr_embs, train_idx, val_idx) -> dict:
    """AUC + paired cos using the RAW (unprojected) embeddings — same eval setup
    as the probe. This is the floor that the head needs to beat."""
    tr_f = fail_embs[train_idx]; tr_c = corr_embs[train_idx]
    va_f = fail_embs[val_idx];   va_c = corr_embs[val_idx]
    X_tr = np.vstack([tr_f, tr_c])
    y_tr = np.concatenate([np.ones(len(tr_f)), np.zeros(len(tr_c))])
    X_va = np.vstack([va_f, va_c])
    y_va = np.concatenate([np.ones(len(va_f)), np.zeros(len(va_c))])
    scaler = StandardScaler().fit(X_tr)
    clf = LogisticRegression(max_iter=2000, C=1.0)
    clf.fit(scaler.transform(X_tr), y_tr)
    scores = clf.predict_proba(scaler.transform(X_va))[:, 1]
    auc = roc_auc_score(y_va, scores)
    # paired cos on raw (normalize first)
    va_f_n = va_f / np.linalg.norm(va_f, axis=1, keepdims=True).clip(min=1e-9)
    va_c_n = va_c / np.linalg.norm(va_c, axis=1, keepdims=True).clip(min=1e-9)
    paired = float(np.mean(np.sum(va_f_n * va_c_n, axis=1)))
    return {"val_auc": float(auc), "val_paired_cos": paired}


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_one_fold(
    fold_idx: int,
    fail_embs: np.ndarray, corr_embs: np.ndarray, group_ids: np.ndarray,
    train_idx: np.ndarray, val_idx: np.ndarray,
    args,
):
    print(f"\n{'='*70}\nFold {fold_idx+1}/{args.n_folds}\n{'='*70}")
    print(f"  train: {len(train_idx)} pairs   val: {len(val_idx)} pairs")

    # Pre-fold baseline
    base = raw_baseline_auc(fail_embs, corr_embs, train_idx, val_idx)
    print(f"  Raw-embedding baseline → AUC {base['val_auc']:.3f}, "
          f"paired cos {base['val_paired_cos']:.3f}")

    train_fail = fail_embs[train_idx]
    train_corr = corr_embs[train_idx]
    train_groups = group_ids[train_idx]

    val_fail = fail_embs[val_idx]
    val_corr = corr_embs[val_idx]

    # Set up training
    device = torch.device(args.device)
    head = ProjectionHead(
        input_dim=fail_embs.shape[1],
        hidden_dim=args.hidden_dim,
        output_dim=args.output_dim,
        dropout=args.dropout,
    ).to(device)
    n_params = sum(p.numel() for p in head.parameters())
    print(f"  Head: {fail_embs.shape[1]} → {args.hidden_dim} → {args.output_dim}  "
          f"({n_params/1e6:.2f}M params)")

    optimizer = torch.optim.AdamW(
        head.parameters(), lr=args.lr, weight_decay=args.weight_decay,
    )

    ds = PairedRecords(train_fail, train_corr, train_groups)
    loader = DataLoader(
        ds, batch_size=args.batch_size, shuffle=True,
        collate_fn=collate_paired, drop_last=False,
    )

    best = {"val_auc": -1.0, "epoch": -1, "val_paired_cos": 1.0}
    epochs_since_improve = 0
    best_state = None
    history = []

    print(f"  Loss: SupCon (τ={args.temperature})"
          f" + {args.lambda_pair} × pair-repulsion (margin={args.pair_margin})"
          f"   input_noise={args.input_noise_std}")

    t0 = time.time()
    for epoch in range(args.max_epochs):
        # ── train ──
        head.train()
        epoch_supcon = 0.0
        epoch_pair   = 0.0
        epoch_total  = 0.0
        n_batches    = 0
        for fails, corrs in loader:
            fails = fails.to(device, non_blocking=True)
            corrs = corrs.to(device, non_blocking=True)

            if args.input_noise_std > 0:
                fails = fails + torch.randn_like(fails) * args.input_noise_std
                corrs = corrs + torch.randn_like(corrs) * args.input_noise_std

            z_fail = head(fails)
            z_corr = head(corrs)

            # SupCon: concat and label
            z = torch.cat([z_fail, z_corr], dim=0)
            y = torch.cat([
                torch.ones(len(z_fail), dtype=torch.long, device=device),
                torch.zeros(len(z_corr), dtype=torch.long, device=device),
            ])
            l_supcon = supcon_loss(z, y, temperature=args.temperature)

            # Within-question pair repulsion (zero if lambda_pair == 0)
            if args.lambda_pair > 0:
                l_pair = pair_repulsion_loss(z_fail, z_corr,
                                             margin=args.pair_margin)
            else:
                l_pair = torch.tensor(0.0, device=device)

            loss = l_supcon + args.lambda_pair * l_pair

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_supcon += l_supcon.item()
            epoch_pair   += l_pair.item()
            epoch_total  += loss.item()
            n_batches    += 1

        epoch_supcon /= max(1, n_batches)
        epoch_pair   /= max(1, n_batches)
        epoch_total  /= max(1, n_batches)

        # ── eval ──
        eval_res = evaluate_fold(head, train_fail, train_corr,
                                 val_fail, val_corr, device)
        history.append({
            "epoch":      epoch,
            "loss_total":  epoch_total,
            "loss_supcon": epoch_supcon,
            "loss_pair":   epoch_pair,
            **eval_res,
        })

        improved = eval_res["val_auc"] > best["val_auc"] + 1e-4
        if improved:
            best = {"val_auc":        eval_res["val_auc"],
                    "val_paired_cos": eval_res["val_paired_cos"],
                    "epoch":          epoch}
            best_state = {k: v.detach().cpu().clone()
                          for k, v in head.state_dict().items()}
            epochs_since_improve = 0
        else:
            epochs_since_improve += 1

        flag = " ★" if improved else ""
        print(f"  ep {epoch:3d}  L={epoch_total:.3f} "
              f"(sup {epoch_supcon:.3f} pair {epoch_pair:.3f})  "
              f"val AUC {eval_res['val_auc']:.3f}  "
              f"paired {eval_res['val_paired_cos']:+.3f}"
              f"  best {best['val_auc']:.3f}{flag}")

        if epochs_since_improve >= args.patience:
            print(f"  ↳ early stop (no improvement for {args.patience} epochs)")
            break

    elapsed = time.time() - t0
    print(f"  Fold {fold_idx+1} done in {elapsed:.0f}s. "
          f"Best: AUC {best['val_auc']:.3f} (epoch {best['epoch']}), "
          f"paired cos {best['val_paired_cos']:+.3f}")
    print(f"  Δ AUC vs raw:           {best['val_auc'] - base['val_auc']:+.3f}")
    print(f"  Δ paired cos vs raw:    {best['val_paired_cos'] - base['val_paired_cos']:+.3f}")

    # Save fold checkpoint
    fold_path = Path(args.ckpt_dir) / f"fold_{fold_idx:d}.pt"
    fold_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "fold":            fold_idx,
        "head_state":      best_state,
        "best_val_auc":    best["val_auc"],
        "best_val_paired": best["val_paired_cos"],
        "best_epoch":      best["epoch"],
        "input_dim":       fail_embs.shape[1],
        "hidden_dim":      args.hidden_dim,
        "output_dim":      args.output_dim,
        "raw_baseline":    base,
        "history":         history,
        "config":          vars(args),
    }, fold_path)
    print(f"  → saved to {fold_path}")

    return {
        "fold":            fold_idx,
        "best_val_auc":    best["val_auc"],
        "best_val_paired": best["val_paired_cos"],
        "raw_val_auc":     base["val_auc"],
        "raw_val_paired":  base["val_paired_cos"],
        "epoch":           best["epoch"],
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    Path(args.ckpt_dir).mkdir(parents=True, exist_ok=True)

    # ── Load cached embeddings ────────────────────────────────────────────
    print(f"Loading embeddings from {args.embedding_cache} …")
    cache = np.load(args.embedding_cache)
    fail_embs = cache["fail"]
    corr_embs = cache["corr"]
    print(f"  shape: fail {fail_embs.shape}, corr {corr_embs.shape}")
    assert fail_embs.shape == corr_embs.shape, \
        "fail and corr arrays must have matching shapes"

    # ── Load group IDs ────────────────────────────────────────────────────
    group_ids, records = load_group_ids(args.data)
    assert len(group_ids) == len(fail_embs), (
        f"Mismatch: {len(group_ids)} group IDs vs {len(fail_embs)} embeddings. "
        f"Make sure --data matches the file used by encoder_comparison_probe."
    )
    n_questions = len(set(group_ids))
    print(f"  {len(group_ids)} records, {n_questions} unique questions")

    # ── Set seed ─────────────────────────────────────────────────────────
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # ── GroupKFold ───────────────────────────────────────────────────────
    gkf = GroupKFold(n_splits=args.n_folds)
    splits = list(gkf.split(fail_embs, np.zeros(len(fail_embs)), group_ids))

    # ── Train each fold ─────────────────────────────────────────────────
    fold_results = []
    for fold_idx, (train_idx, val_idx) in enumerate(splits):
        r = train_one_fold(
            fold_idx, fail_embs, corr_embs, group_ids,
            train_idx, val_idx, args,
        )
        fold_results.append(r)

    # ── Aggregate ───────────────────────────────────────────────────────
    print(f"\n{'='*70}\nSUMMARY across {args.n_folds} folds\n{'='*70}")
    print(f"{'fold':<6} {'raw AUC':<10} {'head AUC':<10} {'Δ AUC':<10} "
          f"{'raw paired':<12} {'head paired':<12} {'Δ paired':<10}")
    for r in fold_results:
        print(f"{r['fold']:<6} "
              f"{r['raw_val_auc']:<10.3f} {r['best_val_auc']:<10.3f} "
              f"{r['best_val_auc']-r['raw_val_auc']:+.3f}     "
              f"{r['raw_val_paired']:<12.3f} {r['best_val_paired']:<+12.3f} "
              f"{r['best_val_paired']-r['raw_val_paired']:+.3f}")

    mean_raw_auc  = np.mean([r["raw_val_auc"]    for r in fold_results])
    mean_head_auc = np.mean([r["best_val_auc"]   for r in fold_results])
    std_head_auc  = np.std( [r["best_val_auc"]   for r in fold_results])
    mean_raw_pc   = np.mean([r["raw_val_paired"] for r in fold_results])
    mean_head_pc  = np.mean([r["best_val_paired"]for r in fold_results])

    print(f"\nMean raw AUC:    {mean_raw_auc:.3f}")
    print(f"Mean head AUC:   {mean_head_auc:.3f} ± {std_head_auc:.3f}")
    print(f"Δ AUC:           {mean_head_auc - mean_raw_auc:+.3f}")
    print(f"Mean raw paired cos:  {mean_raw_pc:+.3f}")
    print(f"Mean head paired cos: {mean_head_pc:+.3f}")
    print(f"Δ paired cos:         {mean_head_pc - mean_raw_pc:+.3f}")

    # ── Pick best fold as the "wrapped encoder" for Phase 2 ─────────────
    best_fold = max(fold_results, key=lambda r: r["best_val_auc"])
    print(f"\nBest fold: {best_fold['fold']} "
          f"(val AUC {best_fold['best_val_auc']:.3f})")

    best_fold_ckpt = torch.load(
        Path(args.ckpt_dir) / f"fold_{best_fold['fold']:d}.pt",
        map_location="cpu",
    )
    wrapped_path = Path(args.ckpt_dir) / "wrapped_encoder.pt"
    torch.save({
        "head_state":   best_fold_ckpt["head_state"],
        "input_dim":    best_fold_ckpt["input_dim"],
        "hidden_dim":   best_fold_ckpt["hidden_dim"],
        "output_dim":   best_fold_ckpt["output_dim"],
        "source_fold":  best_fold["fold"],
        "val_auc":      best_fold["best_val_auc"],
        "val_paired":   best_fold["best_val_paired"],
        "config":       vars(args),
    }, wrapped_path)
    print(f"→ wrapped encoder saved to {wrapped_path}")

    # ── Save aggregate results ─────────────────────────────────────────
    results_path = Path(args.ckpt_dir) / "results.json"
    with open(results_path, "w") as f:
        json.dump({
            "folds":               fold_results,
            "mean_raw_auc":        float(mean_raw_auc),
            "mean_head_auc":       float(mean_head_auc),
            "std_head_auc":        float(std_head_auc),
            "delta_auc":           float(mean_head_auc - mean_raw_auc),
            "mean_raw_paired":     float(mean_raw_pc),
            "mean_head_paired":    float(mean_head_pc),
            "delta_paired":        float(mean_head_pc - mean_raw_pc),
            "best_fold":           best_fold["fold"],
            "config":              vars(args),
        }, f, indent=2)
    print(f"→ aggregate results saved to {results_path}")


if __name__ == "__main__":
    main()