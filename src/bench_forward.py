"""Measure real CPU forward-pass throughput so the eval budget is chosen from data.

Usage: bench_forward.py <model_dir> [--lens 16,64,128] [--dtype bf16|fp32]
"""
import os, sys, time, gc, argparse
os.environ.setdefault("OMP_NUM_THREADS", "6")
os.environ.setdefault("MKL_NUM_THREADS", "6")

import torch
import psutil
from transformers import AutoTokenizer, AutoConfig, AutoModelForImageTextToText, Qwen3_5ForCausalLM


def load(path, dtype):
    cfg = AutoConfig.from_pretrained(path, trust_remote_code=True)
    cls = Qwen3_5ForCausalLM if getattr(cfg, "model_type", "") == "qwen3_5_text" else AutoModelForImageTextToText
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    m = cls.from_pretrained(path, dtype=dtype, device_map="cpu",
                            low_cpu_mem_usage=True, trust_remote_code=True)
    m.eval()
    return tok, m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_path")
    ap.add_argument("--lens", default="16,64,128")
    ap.add_argument("--dtype", default="bf16")
    args = ap.parse_args()

    dt = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    t0 = time.time()
    tok, model = load(args.model_path, dt)
    print(f"LOAD_S: {time.time()-t0:.1f}  params={sum(p.numel() for p in model.parameters())/1e6:.1f}M", flush=True)
    proc = psutil.Process(os.getpid())

    tc = getattr(model.config, "text_config", model.config)
    vocab = tc.vocab_size
    for n in [int(x) for x in args.lens.split(",")]:
        ids = torch.randint(1000, vocab - 1000, (1, n), dtype=torch.long)
        t0 = time.time()
        with torch.no_grad():
            model(ids)
        dt_s = time.time() - t0
        print(f"TOK={n:4d}  FORWARD_S={dt_s:8.2f}  TOK_PER_S={n/max(dt_s,1e-9):7.2f}  "
              f"RSS_GB={proc.memory_info().rss/1e9:.2f}", flush=True)
    del model; gc.collect()


if __name__ == "__main__":
    main()
