"""Standardized evaluation for a HuggingFace model directory on CPU."""
import os, sys, json, gc, time, ast, argparse
os.environ.setdefault("OMP_NUM_THREADS", "6")
os.environ.setdefault("MKL_NUM_THREADS", "6")

import torch
import psutil
from transformers import AutoTokenizer, AutoConfig, AutoModelForImageTextToText, Qwen3_5ForCausalLM


def load(model_path):
    """Load a model directory with the class its own config declares.

    Explicit dispatch (rather than try/except) matters: loading the multimodal
    checkpoint through AutoModelForCausalLM would leave the text weights
    unmatched (keys are prefixed ``model.language_model.``) and silently
    evaluate randomly initialised parameters.
    """
    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    cfg = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    mt = getattr(cfg, "model_type", "")
    if mt == "qwen3_5_text":
        model = Qwen3_5ForCausalLM.from_pretrained(
            model_path, dtype=torch.bfloat16, device_map="cpu",
            low_cpu_mem_usage=True, trust_remote_code=True,
        )
    else:
        model = AutoModelForImageTextToText.from_pretrained(
            model_path, dtype=torch.bfloat16, device_map="cpu",
            low_cpu_mem_usage=True, trust_remote_code=True,
        )
    model.eval()
    return tok, model


def get_text_model(model):
    # unwrap to language model if multimodal
    for attr in ["model", "language_model", "text_model"]:
        if hasattr(model, attr):
            m = getattr(model, attr)
            if hasattr(m, "layers"):
                return m
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_path")
    ap.add_argument("--max-val-tokens", type=int, default=128)
    ap.add_argument("--val-samples", type=int, default=8,
                    help="fixed val subset; CPU throughput makes the full 32 x 256 budget unaffordable")
    ap.add_argument("--syntax-prompts", type=int, default=5)
    ap.add_argument("--gen-tokens", type=int, default=12)
    args = ap.parse_args()

    proc = psutil.Process(os.getpid())
    tok, model = load(args.model_path)
    params = sum(p.numel() for p in model.parameters())

    dtypes = {str(p.dtype) for p in model.parameters()}
    print(f"WEIGHT_DTYPES: {sorted(dtypes)}")

    # read val set
    val_texts = []
    with open("data/code_calib.jsonl", encoding="utf-8") as f:
        for line in f:
            o = json.loads(line)
            if o.get("split") == "val":
                val_texts.append(o["text"])

    n_used = min(len(val_texts), args.val_samples)
    val_texts = val_texts[:n_used]
    print(f"EVAL_BUDGET: samples={n_used} max_tokens={args.max_val_tokens}", flush=True)

    # Peak RAM tracking
    peak_rss = proc.memory_info().rss

    # Val loss
    total_loss = 0.0
    total_tokens = 0
    with torch.no_grad():
        for _vi, t in enumerate(val_texts, 1):
            ids = tok(t, return_tensors="pt", truncation=True, max_length=args.max_val_tokens).input_ids
            if ids.shape[1] < 2:
                continue
            out = model(ids, labels=ids)
            loss = out.loss
            n = ids.shape[1] - 1
            total_loss += float(loss.item()) * n
            total_tokens += n
            cur = proc.memory_info().rss
            if cur > peak_rss:
                peak_rss = cur
            print(f"  [val {_vi}/{len(val_texts)}] loss={float(loss.item()):.4f} "
                  f"run_loss={total_loss/max(total_tokens,1):.4f} rss={cur/(1024**3):.2f}GB", flush=True)
    val_loss = total_loss / max(total_tokens, 1)
    val_ppl = float(torch.exp(torch.tensor(val_loss)).item())

    # Throughput: generate a few tokens on a sample
    sample = val_texts[0] if val_texts else "def f():\n    return 1\n"
    ids = tok(sample, return_tensors="pt").input_ids
    t0 = time.time()
    with torch.no_grad():
        for _ in range(2):
            model(ids)
    dt = time.time() - t0
    tokens_per_sec = (ids.shape[1] * 2) / max(dt, 1e-6)

    # Syntax pass rate: complete 10 prompts
    prompts = [
        "def add(a, b):\n    return ",
        "def factorial(n):\n    if n <= 1:\n        return ",
        "class Point:\n    def __init__(self, x, y):\n        self.x = x\n        ",
        "def is_even(n):\n    return ",
        "def reverse(s):\n    return ",
        "def max_of_list(lst):\n    m = lst[0]\n    for x in lst:\n        if x > m:\n            m = x\n    return ",
        "def gcd(a, b):\n    while b:\n        a, b = b, ",
        "def fib(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, ",
        "def count_vowels(s):\n    return sum(1 for c in s if c.lower() in ",
        "def square(x):\n    return ",
    ]
    prompts = prompts[: args.syntax_prompts]
    print(f"SYNTAX_BUDGET: prompts={len(prompts)} gen_tokens={args.gen_tokens}", flush=True)
    passed = 0
    for _pi, p in enumerate(prompts, 1):
        print(f"  [syntax {_pi}/{len(prompts)}]", flush=True)
        try:
            in_ids = tok(p, return_tensors="pt").input_ids
            with torch.no_grad():
                out_ids = model.generate(in_ids, max_new_tokens=args.gen_tokens, do_sample=False, pad_token_id=tok.eos_token_id)
            gen = tok.decode(out_ids[0][in_ids.shape[1]:], skip_special_tokens=True)
            code = p + gen
            ast.parse(code)
            passed += 1
        except Exception:
            pass
    syntax_rate = 100.0 * passed / len(prompts)

    peak_gb = peak_rss / (1024**3)
    print(f"PARAMS_M: {params/1e6:.2f}")
    print(f"PEAK_RAM_GB: {peak_gb:.3f}")
    print(f"TOKENS_PER_SEC: {tokens_per_sec:.2f}")
    print(f"VAL_LOSS: {val_loss:.6f}")
    print(f"VAL_PPL: {val_ppl:.4f}")
    print(f"SYNTAX_PASS_RATE: {syntax_rate:.1f}")

    del model; gc.collect()


if __name__ == "__main__":
    main()
