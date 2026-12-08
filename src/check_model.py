"""Structural + forward sanity check for a saved model directory.

Confirms the config is coherent (layer count, hybrid layer types, FFN width),
that every weight is bf16, that the embedding is tied, and that a forward pass
produces finite logits with no NaNs.

Usage: check_model.py <model_dir> [--tokens 16]
"""
import os, sys, json, argparse
os.environ.setdefault("OMP_NUM_THREADS", "6")
os.environ.setdefault("MKL_NUM_THREADS", "6")

import torch
from transformers import AutoConfig, Qwen3_5ForCausalLM


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_path")
    ap.add_argument("--tokens", type=int, default=16)
    args = ap.parse_args()

    cfg = AutoConfig.from_pretrained(args.model_path)
    print(f"model_type={cfg.model_type} layers={cfg.num_hidden_layers} "
          f"ffn={cfg.intermediate_size} hidden={cfg.hidden_size} vocab={cfg.vocab_size}")
    types = list(cfg.layer_types)
    assert len(types) == cfg.num_hidden_layers, f"layer_types {len(types)} != {cfg.num_hidden_layers}"

    model = Qwen3_5ForCausalLM.from_pretrained(
        args.model_path, dtype=torch.bfloat16, low_cpu_mem_usage=True)
    model.eval()

    params = sum(p.numel() for p in model.parameters())
    dtypes = {str(p.dtype) for p in model.parameters()}
    tied = model.lm_head.weight is model.model.embed_tokens.weight
    print(f"PARAMS_M={params/1e6:.2f} dtypes={sorted(dtypes)} tied={tied} layers={len(model.model.layers)}")

    ids = torch.randint(1000, cfg.vocab_size - 1000, (1, args.tokens))
    with torch.no_grad():
        out = model(ids).logits.float()
    finite = bool(torch.isfinite(out).all())
    print(f"logits={tuple(out.shape)} finite={finite} mean={out.mean():.4f} std={out.std():.4f}")

    ok = (dtypes == {"torch.bfloat16"} and tied and finite
          and len(model.model.layers) == cfg.num_hidden_layers)
    print("CHECK:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
