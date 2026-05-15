"""
k_rollout_aggregate.py — combine baseline + critiques + per-arm pass-2 outputs
into final per-problem K-rollout results and bootstrapped accuracy / CIs.

This is a CPU-only script. Run after all generation scripts (k_rollout_critiques,
k_rollout_pass2 for each arm) have finished.

Inputs
------
--baseline_dir : directory of baseline shard JSONLs (Arms 1 and 2 source)
--critiques    : critiques JSONL
--pass2        : one or more pass-2 output files from k_rollout_pass2.py.
                 Each is auto-tagged by the "arm" field inside its records.

Outputs
-------
--out_per_problem : JSONL with one record per problem, all arms combined.
--out_summary     : JSON with point estimates, 95% bootstrap CIs, and
                    pairwise comparison CIs.

Per-problem record schema:
    {
      "global_problem_idx": int,
      "question": str,
      "expected": int,
      "arm1_correct":      bool   # K=1 baseline (sample[0])
      "arm2_K1_oracle":    bool   # K=1 oracle (same as arm1)
      "arm2_K1_majority":  bool   # K=1 majority
      "arm2_K2_oracle":    bool   # K=2 oracle from baseline samples
      "arm2_K2_majority":  bool
      "arm2_K3_oracle":    bool
      "arm2_K3_majority":  bool
      "arm2_K5_oracle":    bool
      "arm2_K5_majority":  bool
      "<arm_name>_correct": bool  # K=2 conditioned/prepended: any of (pass1, pass2) correct
      ...
    }
"""

from __future__ import annotations

import argparse
import json
import os
import random
from collections import Counter, defaultdict


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--baseline_dir", default="./results/baseline_curve")
    p.add_argument("--critiques", required=True)
    p.add_argument("--pass2", nargs="+", required=True,
                   help="One or more pass-2 JSONL files (one per arm).")
    p.add_argument("--out_per_problem",
                   default="./results/k_rollout/per_problem.jsonl")
    p.add_argument("--out_summary",
                   default="./results/k_rollout/summary.json")
    p.add_argument("--n_bootstrap", type=int, default=1000)
    p.add_argument("--bootstrap_seed", type=int, default=42)
    return p.parse_args()


def load_baseline_records(baseline_dir: str) -> list[dict]:
    recs: list[dict] = []
    for fname in sorted(os.listdir(baseline_dir)):
        if not fname.endswith(".jsonl") or "_summary" in fname:
            continue
        with open(os.path.join(baseline_dir, fname)) as f:
            for line in f:
                line = line.strip()
                if line:
                    recs.append(json.loads(line))
    recs.sort(key=lambda r: r["global_problem_idx"])
    return recs


def load_jsonl(path: str) -> list[dict]:
    out = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


# ---------------------------------------------------------------------------
# Pass@K computation from baseline samples
# ---------------------------------------------------------------------------

def pass_at_k(predictions: list, expected, K: int) -> tuple[bool, bool]:
    """Return (oracle, majority) for first K predictions."""
    first_K = predictions[:K]
    oracle = any(p is not None and p == expected for p in first_K)
    non_none = [p for p in first_K if p is not None]
    if non_none:
        most_common, _ = Counter(non_none).most_common(1)[0]
        majority = (most_common == expected)
    else:
        majority = False
    return oracle, majority


# ---------------------------------------------------------------------------
# Bootstrap CI
# ---------------------------------------------------------------------------

def bootstrap_mean_ci(values: list[float], n_boot: int, seed: int,
                      alpha: float = 0.05) -> tuple[float, float, float]:
    """Return (mean, lo, hi) for a 1-alpha bootstrap CI."""
    if not values:
        return 0.0, 0.0, 0.0
    rng = random.Random(seed)
    n = len(values)
    boot_means = []
    for _ in range(n_boot):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        boot_means.append(sum(sample) / n)
    boot_means.sort()
    lo = boot_means[int(alpha / 2 * n_boot)]
    hi = boot_means[int((1 - alpha / 2) * n_boot)]
    mean = sum(values) / n
    return mean, lo, hi


def bootstrap_diff_ci(values_a: list[float], values_b: list[float],
                      n_boot: int, seed: int,
                      alpha: float = 0.05) -> tuple[float, float, float]:
    """
    Paired bootstrap on (a_i - b_i) over indices i. Requires equal length
    and assumes the i-th entry of each list corresponds to the same problem.
    """
    assert len(values_a) == len(values_b)
    diffs = [a - b for a, b in zip(values_a, values_b)]
    return bootstrap_mean_ci(diffs, n_boot, seed)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()

    # ── Load all sources ───────────────────────────────────────────────────
    baseline = load_baseline_records(args.baseline_dir)
    print(f"Loaded {len(baseline)} baseline records")

    critiques_by_idx: dict[int, dict] = {
        r["global_problem_idx"]: r for r in load_jsonl(args.critiques)
    }
    print(f"Loaded {len(critiques_by_idx)} critiques")

    # Each pass-2 file may contain a different arm name. Index by (arm, idx).
    pass2_by_arm: dict[str, dict[int, dict]] = defaultdict(dict)
    for path in args.pass2:
        recs = load_jsonl(path)
        for r in recs:
            arm = r["arm"]
            pass2_by_arm[arm][r["global_problem_idx"]] = r
        if recs:
            print(f"  {path}: {len(recs)} records, arm='{recs[0]['arm']}'")

    arm_names = sorted(pass2_by_arm.keys())
    print(f"Conditioned/prepended arms found: {arm_names}")

    # ── Build per-problem records ──────────────────────────────────────────
    per_problem: list[dict] = []
    # Per-arm signal vectors aligned to per_problem ordering — for bootstrap.
    arm_signals: dict[str, list[int]] = defaultdict(list)
    # Baseline signals
    arm1_signals = []
    arm2_signals = {f"K{K}_{mode}": [] for K in (1, 2, 3, 5)
                                       for mode in ("oracle", "majority")}

    for rec in baseline:
        idx = rec["global_problem_idx"]
        expected = rec.get("expected")
        preds    = rec.get("predictions", [])
        if expected is None or not preds:
            continue

        # ── Arm 1 (K=1, just sample[0]) ────────────────────────────────────
        arm1_correct = (preds[0] is not None and preds[0] == expected)

        # ── Arm 2 (K=5 independent sampling, K ∈ {1,2,3,5}) ────────────────
        arm2_results = {}
        for K in (1, 2, 3, 5):
            oracle, majority = pass_at_k(preds, expected, K)
            arm2_results[f"K{K}_oracle"]   = oracle
            arm2_results[f"K{K}_majority"] = majority

        # ── Conditioned / prepended arms (K=2: pass-1 + pass-2 oracle) ─────
        # pass1 is preds[0]. pass2 comes from pass2_by_arm[arm][idx].
        arm_results = {}
        for arm in arm_names:
            p2 = pass2_by_arm[arm].get(idx)
            if p2 is None:
                # Pass-1 must have been correct (no critique → no pass-2 run).
                # K=2 oracle is just pass-1 correctness.
                arm_results[arm] = arm1_correct
            else:
                # Pass-2 was run. K=2 oracle = pass-1 OR pass-2 correct.
                # (Since pass-2 is only run when pass-1 was wrong, this
                #  effectively equals pass-2 correctness on the failed subset.)
                pass2_correct = bool(p2.get("pass2_correct", False))
                arm_results[arm] = arm1_correct or pass2_correct

        # ── Record ─────────────────────────────────────────────────────────
        out_rec = {
            "global_problem_idx": idx,
            "question":           rec["question"],
            "expected":           expected,
            "arm1_correct":       arm1_correct,
        }
        for k, v in arm2_results.items():
            out_rec[f"arm2_{k}"] = bool(v)
        for arm, v in arm_results.items():
            out_rec[f"{arm}_correct"] = bool(v)

        per_problem.append(out_rec)

        # Build signal lists in the same order
        arm1_signals.append(int(arm1_correct))
        for k, v in arm2_results.items():
            arm2_signals[k].append(int(v))
        for arm, v in arm_results.items():
            arm_signals[arm].append(int(v))

    print(f"\nBuilt {len(per_problem)} per-problem records.")

    # ── Write per-problem JSONL ────────────────────────────────────────────
    os.makedirs(os.path.dirname(args.out_per_problem) or ".", exist_ok=True)
    with open(args.out_per_problem, "w") as f:
        for r in per_problem:
            f.write(json.dumps(r) + "\n")
    print(f"Wrote per-problem → {args.out_per_problem}")

    # ── Summary with bootstrap CIs ─────────────────────────────────────────
    summary = {
        "n_problems": len(per_problem),
        "n_bootstrap": args.n_bootstrap,
        "accuracy": {},
        "pairwise_diffs": {},
    }

    def add_acc(name, signals):
        mean, lo, hi = bootstrap_mean_ci(
            signals, args.n_bootstrap, args.bootstrap_seed,
        )
        summary["accuracy"][name] = {
            "mean": round(mean, 4),
            "ci95_lo": round(lo, 4),
            "ci95_hi": round(hi, 4),
        }

    add_acc("arm1", arm1_signals)
    for k, sigs in arm2_signals.items():
        add_acc(f"arm2_{k}", sigs)
    for arm, sigs in arm_signals.items():
        add_acc(f"{arm}", sigs)

    # Pairwise comparisons of interest (only built if both sides are present)
    def add_diff(a_name, b_name, a_sigs, b_sigs):
        if not a_sigs or not b_sigs:
            return
        mean, lo, hi = bootstrap_diff_ci(
            a_sigs, b_sigs, args.n_bootstrap, args.bootstrap_seed,
        )
        summary["pairwise_diffs"][f"{a_name} - {b_name}"] = {
            "mean": round(mean, 4),
            "ci95_lo": round(lo, 4),
            "ci95_hi": round(hi, 4),
        }

    # Standard comparisons for each conditioned arm
    for arm, sigs in arm_signals.items():
        add_diff(f"{arm}", "arm1",
                 sigs, arm1_signals)
        add_diff(f"{arm}", "arm2_K2_majority",
                 sigs, arm2_signals["K2_majority"])
        add_diff(f"{arm}", "arm2_K2_oracle",
                 sigs, arm2_signals["K2_oracle"])
        add_diff(f"{arm}", "arm2_K5_majority",
                 sigs, arm2_signals["K5_majority"])
        add_diff(f"{arm}", "arm2_K5_oracle",
                 sigs, arm2_signals["K5_oracle"])

    # Cross-arm comparisons (e.g. v2_qchain vs prepended, v2_qchain vs v2_qcchain)
    arm_names_sorted = sorted(arm_signals.keys())
    for i, a in enumerate(arm_names_sorted):
        for b in arm_names_sorted[i+1:]:
            add_diff(a, b, arm_signals[a], arm_signals[b])

    with open(args.out_summary, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Wrote summary → {args.out_summary}")

    # Print headline
    print("\n" + "=" * 68)
    print("HEADLINE NUMBERS")
    print("=" * 68)
    for name, acc in summary["accuracy"].items():
        print(f"  {name:<28} {acc['mean']:.1%}  "
              f"[{acc['ci95_lo']:.1%}, {acc['ci95_hi']:.1%}]")
    print("\nKey pairwise diffs (positive = first arm better):")
    for name, diff in summary["pairwise_diffs"].items():
        marker = " *" if (diff["ci95_lo"] > 0 or diff["ci95_hi"] < 0) else ""
        print(f"  {name:<48} {diff['mean']:+.2%}  "
              f"[{diff['ci95_lo']:+.2%}, {diff['ci95_hi']:+.2%}]{marker}")
    print("  (* = 95% CI excludes zero)")


if __name__ == "__main__":
    main()