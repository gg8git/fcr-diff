import os
import json
import re
import torch
import sys
import argparse
from datasets import load_dataset, concatenate_datasets
from transformers import AutoTokenizer, AutoModel

sys.path.append(os.path.abspath("./LLaDA"))
from generate import generate

# ---------------------------------------------------------------------------
# Data utilities
# ---------------------------------------------------------------------------

def import_data():
    os.makedirs("./data/math/raw", exist_ok=True)
    os.makedirs("./data/gsm8k/raw", exist_ok=True)

    print("Downloading MATH dataset (EleutherAI/hendrycks_math)...")
    MATH_SUBSETS = [
        'algebra', 'counting_and_probability', 'geometry',
        'intermediate_algebra', 'number_theory', 'prealgebra', 'precalculus'
    ]
    math_train = concatenate_datasets([
        load_dataset('EleutherAI/hendrycks_math', s, split='train')
        for s in MATH_SUBSETS
    ])
    math_test = concatenate_datasets([
        load_dataset('EleutherAI/hendrycks_math', s, split='test')
        for s in MATH_SUBSETS
    ])
    math_train.to_json("./data/math/raw/train.jsonl")
    math_test.to_json("./data/math/raw/test.jsonl")
    print(f"  Train: {len(math_train)} problems")
    print(f"  Test:  {len(math_test)} problems")

    print("Downloading GSM8K dataset...")
    gsm8k = load_dataset("openai/gsm8k", "main")
    gsm8k["train"].to_json("./data/gsm8k/raw/train.jsonl")
    gsm8k["test"].to_json("./data/gsm8k/raw/test.jsonl")
    print("Done.")


def load_jsonl(path, limit=None):
    records = []
    with open(path, "r") as f:
        for line in f:
            records.append(json.loads(line))
            if limit and len(records) >= limit:
                break
    return records


def extract_expected_answer(answer_str):
    """
    GSM8K ground-truth format:  '<reasoning> #### <integer>'
    Returns the integer answer, or None if parsing fails.
    """
    parts = answer_str.split("####")
    if len(parts) == 2:
        raw = parts[1].strip().replace(',', '')
        try:
            return int(raw)
        except ValueError:
            return None
    return None


def extract_ground_truth_chain(answer_str):
    """
    Returns the reasoning chain portion of a GSM8K answer (everything
    before ####), stripped of whitespace.  Used as correct_chain in
    training triples.
    """
    parts = answer_str.split("####")
    return parts[0].strip() if parts else ""


def extract_predicted_answer(output_str):
    """
    Extract the final integer answer from LLaDA's free-form output.

    Strategy (in priority order):
        1. LaTeX boxed: \\boxed{X}
        2. Explicit answer patterns: 'The answer is X', 'answer: X', '= X' at end.
        3. Last integer in the output (fallback).
    """
    text = output_str.replace(',', '')

    # 1. LaTeX boxed — highest priority since we explicitly prompt for it
    boxed = re.search(r'\\boxed\{(-?\d+)\}', text)
    if boxed:
        try:
            return int(boxed.group(1))
        except ValueError:
            pass

    # 2. Explicit answer phrase near end of string
    explicit = re.search(
        r'(?:the answer is|answer\s*:\s*|=\s*)(-?\d+)\s*\.?\s*$',
        text, re.IGNORECASE
    )
    if explicit:
        try:
            return int(explicit.group(1))
        except ValueError:
            pass

    # 3. Last integer fallback
    integers = re.findall(r'-?\b\d+\b(?!\.\d)', text)
    if integers:
        try:
            return int(integers[-1])
        except ValueError:
            pass

    return None


def extract_math_answer(solution_str: str):
    """
    MATH solutions embed the answer as \\boxed{...}.
    Returns the raw string inside the box.
    """
    match = re.search(r'\\boxed\{([^}]+)\}', solution_str)
    return match.group(1).strip() if match else None


def math_answers_equal(expected: str, predicted: str) -> bool:
    """
    String equality after normalizing whitespace and simple LaTeX.
    """
    if expected is None or predicted is None:
        return False
    norm = lambda s: s.replace(' ', '').replace('{', '').replace('}', '')
    return norm(expected) == norm(predicted)


# ---------------------------------------------------------------------------
# Model utilities
# ---------------------------------------------------------------------------

def load_model(model_path="GSAI-ML/LLaDA-8B-Instruct", device='cuda'):
    print("Loading LLaDA-8B-Instruct model and tokenizer...")
    model = AutoModel.from_pretrained(
        model_path,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16
    ).to(device).eval()

    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=True
    )

    if tokenizer.padding_side != 'left':
        tokenizer.padding_side = 'left'

    assert tokenizer.pad_token_id != 126336, (
        "pad_token_id conflicts with mask_id (126336) — generation will be incorrect."
    )

    return model, tokenizer


def run_batch(model, tokenizer, batch, gen_config, device='cuda'):
    """
    Tokenize a batch of problem dicts, run generate(), decode outputs.
    """
    formatting_suffix = "\n\nPlease reason step by step and put your final answer in \\boxed{}."

    messages_batch = [
        [{"role": "user", "content": p["question"] + formatting_suffix}] 
        for p in batch
    ]
    
    prompts = [
        tokenizer.apply_chat_template(
            msg, add_generation_prompt=True, tokenize=False
        )
        for msg in messages_batch
    ]

    encoded = tokenizer(
        prompts,
        add_special_tokens=False,
        padding=True,
        return_tensors="pt"
    )
    input_ids      = encoded['input_ids'].to(device)
    attention_mask = encoded['attention_mask'].to(device)

    out = generate(
        model,
        input_ids,
        attention_mask,
        **gen_config
    )

    return tokenizer.batch_decode(
        out[:, input_ids.shape[1]:], skip_special_tokens=True
    )


def evaluate_output(problem, output_text):
    """
    Parse one LLaDA output against a GSM8K problem dict.
    """
    expected  = extract_expected_answer(problem["answer"])
    predicted = extract_predicted_answer(output_text)
    correct   = (predicted is not None) and (predicted == expected)

    return {
        "question":       problem["question"],
        "answer_raw":     problem["answer"],
        "correct_chain":  extract_ground_truth_chain(problem["answer"]),
        "expected":       expected,
        "llada_output":   output_text,
        "predicted":      predicted,
        "correct":        correct,
    }


# ---------------------------------------------------------------------------
# baseline_test  — accuracy check on a sample of test problems
# ---------------------------------------------------------------------------

def baseline_test(model, tokenizer, gen_config, run_suffix, num_problems=50, batch_size=4, device='cuda'):
    """
    Runs LLaDA on `num_problems` examples from the GSM8K test set and reports accuracy.
    """
    out_dir = f"./data/gsm8k/baseline_test_{run_suffix}"
    os.makedirs(out_dir, exist_ok=True)
    test_data = load_jsonl("./data/gsm8k/raw/test.jsonl", limit=num_problems)

    print(f"\n[baseline_test] {len(test_data)} problems | "
          f"gen_length={gen_config['gen_length']}, "
          f"block_length={gen_config['block_length']}, "
          f"steps={gen_config['steps']}, "
          f"temperature={gen_config['temperature']}")

    results  = []
    failures = []

    results_f  = open(f"{out_dir}/results.jsonl",  "w")
    failures_f = open(f"{out_dir}/failures.jsonl", "w")

    try:
        for i in range(0, len(test_data), batch_size):
            batch        = test_data[i:i + batch_size]
            output_texts = run_batch(model, tokenizer, batch, gen_config, device)

            for j, output_text in enumerate(output_texts):
                rec = evaluate_output(batch[j], output_text)
                results.append(rec)

                results_f.write(json.dumps(rec) + "\n")
                results_f.flush()

                if not rec["correct"]:
                    failures.append(rec)
                    failures_f.write(json.dumps(rec) + "\n")
                    failures_f.flush()

                print(
                    f"  [{i+j+1:>3}/{len(test_data)}] "
                    f"Expected: {str(rec['expected']):<8} | "
                    f"Predicted: {str(rec['predicted']):<8} | "
                    f"{'✓' if rec['correct'] else '✗'}"
                )
    finally:
        results_f.close()
        failures_f.close()

    n_correct = sum(r["correct"] for r in results)
    accuracy  = n_correct / len(results) * 100
    print(f"\n[baseline_test] Accuracy: {n_correct}/{len(results)} ({accuracy:.1f}%)")

    if accuracy < 65:
        print("  WARNING: well below expected ~78-79%. "
              "Verify block_length=8 and modeling_llada.py version.")

    return results, failures


# ---------------------------------------------------------------------------
# generate_sols  — process full train set to build training triples
# ---------------------------------------------------------------------------

def generate_sols(model, tokenizer, gen_config, run_suffix, batch_size=4, device='cuda', resume=True, split="train"):
    """
    Runs LLaDA over the entire GSM8K train/test set and saves two JSONL files.
    """
    baseline_dir = "./data/gsm8k/llada_baseline"
    failures_dir = "./data/gsm8k/llada_failures"
    os.makedirs(baseline_dir, exist_ok=True)
    os.makedirs(failures_dir, exist_ok=True)

    baseline_path = f"{baseline_dir}/{split}_{run_suffix}.jsonl"
    failures_path = f"{failures_dir}/{split}_{run_suffix}.jsonl"

    already_done = set()
    if resume and os.path.exists(baseline_path):
        with open(baseline_path, "r") as f:
            for line in f:
                try:
                    already_done.add(json.loads(line)["question"])
                except (json.JSONDecodeError, KeyError):
                    pass
        if already_done:
            print(f"[generate_sols] Resuming — skipping {len(already_done)} "
                  f"already-processed problems.")

    data = load_jsonl(f"./data/gsm8k/raw/{split}.jsonl")
    remaining  = [p for p in data if p["question"] not in already_done]

    print(f"[generate_sols] {len(remaining)} problems to process "
          f"({len(data) - len(remaining)} already done) | "
          f"gen_length={gen_config['gen_length']}, "
          f"block_length={gen_config['block_length']}, "
          f"steps={gen_config['steps']}, "
          f"temperature={gen_config['temperature']}")

    n_correct  = 0
    n_failures = 0

    with open(baseline_path, "a") as base_f, \
         open(failures_path, "a") as fail_f:

        for i in range(0, len(remaining), batch_size):
            batch        = remaining[i:i + batch_size]
            output_texts = run_batch(model, tokenizer, batch, gen_config, device)

            for j, output_text in enumerate(output_texts):
                rec = evaluate_output(batch[j], output_text)

                base_f.write(json.dumps(rec) + "\n")
                base_f.flush()

                if rec["correct"]:
                    n_correct += 1
                else:
                    n_failures += 1
                    triple = {
                        "question":      rec["question"],
                        "failed_chain":  rec["llada_output"],
                        "correct_chain": rec["correct_chain"],
                        "expected":      rec["expected"],
                        "predicted":     rec["predicted"],
                    }
                    fail_f.write(json.dumps(triple) + "\n")
                    fail_f.flush()

                processed = len(already_done) + i + j + 1
                print(
                    f"  [{processed:>5}/{len(data)}] "
                    f"Expected: {str(rec['expected']):<8} | "
                    f"Predicted: {str(rec['predicted']):<8} | "
                    f"{'✓' if rec['correct'] else '✗'}"
                )

    total_processed = n_correct + n_failures + len(already_done)
    print(f"\n[generate_sols] Done.")
    print(f"  Total processed : {total_processed}")
    print(f"  Correct (this run): {n_correct}")
    print(f"  Failures (triples): {n_failures}")
    print(f"  Triples saved to: {failures_path}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description="LLaDA baseline evaluation and training data generation"
    )
    parser.add_argument('--data',         action='store_true',
                        help='Download GSM8K and MATH datasets')
    parser.add_argument('--baseline',     action='store_true',
                        help='Run baseline_test() on test split')
    parser.add_argument('--generate',     action='store_true',
                        help='Run generate_sols() on train/test split')
    parser.add_argument('--model_path',   type=str, default="./model/llada-8b-instruct",
                        help='Path to local model weights or HF repo name')
    parser.add_argument('--model_remote', action='store_true',
                        help='Use remote path for model weights')
    parser.add_argument('--num_problems', type=int, default=50,
                        help='Number of test problems for --baseline (default: 50)')
    parser.add_argument('--batch_size',   type=int, default=4,
                        help='Batch size (reduce to 2 if OOM on A100 40GB)')
    parser.add_argument('--no_resume',    action='store_true',
                        help='Re-process from scratch even if output files exist')
    parser.add_argument('--split',        type=str, default='train',
                        help='Pick a train/test split for generate')
    parser.add_argument('--device',       type=str, default='cuda')
    
    # New dynamic config arguments
    parser.add_argument('--temp',         type=float, default=0.0,
                        help='Temperature for generation (e.g., 0.0, 0.5, 0.8)')
    parser.add_argument('--run_id',       type=int, default=1,
                        help='Run identifier suffix for file saving (e.g., 1, 2)')
    
    args = parser.parse_args()

    # Dynamically build the config based on arguments
    GEN_CONFIG = dict(
        steps=512,           # Scaled up from 256 to match gen_length=512 and block_length=8
        gen_length=512,
        block_length=8,
        temperature=args.temp,
        cfg_scale=0.,
        remasking='low_confidence',
        logits_eos_inf=False,
        confidence_eos_eot_inf=False,
    )

    # Format the dynamic run suffix (e.g. temp0.5 -> temp50_1)
    temp_str = f"temp{int(args.temp * 100):02d}"
    run_suffix = f"{temp_str}_{args.run_id}"

    if args.data:
        import_data()

    if args.baseline or args.generate:
        model_path = "GSAI-ML/LLaDA-8B-Instruct" if args.model_remote else args.model_path
        model, tokenizer = load_model(model_path, args.device)

    if args.baseline:
        baseline_test(
            model=model,
            tokenizer=tokenizer,
            gen_config=GEN_CONFIG,
            run_suffix=run_suffix,
            num_problems=args.num_problems,
            batch_size=args.batch_size,
            device=args.device
        )

    if args.generate:
        generate_sols(
            model=model,
            tokenizer=tokenizer,
            gen_config=GEN_CONFIG,
            run_suffix=run_suffix,
            batch_size=args.batch_size,
            device=args.device,
            resume=not args.no_resume,
            split=args.split
        )
