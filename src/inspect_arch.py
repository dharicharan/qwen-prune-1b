"""Phase 1: Inspect Qwen/Qwen3.5-4B architecture, params, layer types."""
import os, json, gc, sys
os.environ.setdefault("OMP_NUM_THREADS", "6")
os.environ.setdefault("MKL_NUM_THREADS", "6")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import torch
from transformers import AutoConfig, AutoModelForImageTextToText

MODEL_ID = "Qwen/Qwen3.5-4B"
LOCAL_DIR = "C:/models/qwen3.5-4b"

def main():
    print("Loading config...")
    config = AutoConfig.from_pretrained(LOCAL_DIR, trust_remote_code=True)
    text_cfg = getattr(config, "text_config", None)
    print("model_type:", config.model_type)
    print("text_config keys subset:")
    for k in ["hidden_size","intermediate_size","num_hidden_layers","vocab_size","layer_types","full_attention_interval"]:
        if text_cfg is not None and hasattr(text_cfg, k):
            v = getattr(text_cfg, k)
            if isinstance(v, list):
                print(f"  {k}: len={len(v)} {v[:8]}...{v[-2:]}")
            else:
                print(f"  {k}: {v}")

    # dump config
    cfg_dict = config.to_dict()
    with open("arch_spec.json", "w") as f:
        json.dump(cfg_dict, f, indent=2, default=str)
    print("Saved arch_spec.json")

    print("\nLoading model in bfloat16 on CPU (low_cpu_mem_usage)...")
    model = AutoModelForImageTextToText.from_pretrained(
        LOCAL_DIR, dtype=torch.bfloat16, device_map="cpu", low_cpu_mem_usage=True, trust_remote_code=True
    )
    model.eval()

    # param counts
    total = sum(p.numel() for p in model.parameters())
    print(f"\nTOTAL PARAMS: {total} ({total/1e9:.4f} B)  ({total/1e6:.2f} M)")

    # embedding / lm head
    emb = 0; lm = 0
    for name, p in model.named_parameters():
        if "embed" in name.lower():
            emb += p.numel()
        if "lm_head" in name.lower():
            lm += p.numel()
    print(f"Embedding-ish params: {emb/1e6:.2f} M")
    print(f"LM head params: {lm/1e6:.2f} M")

    # per-layer counts: find transformer layers
    # Qwen3.5 text model nested under .model or .language_model
    text_model = None
    for attr in ["model", "language_model", "text_model"]:
        if hasattr(model, attr):
            text_model = getattr(model, attr)
            break
    # find layers
    layers = None
    for cand in [text_model, model]:
        if cand is None: continue
        for attr in ["layers", "h", "blocks"]:
            if hasattr(cand, attr):
                layers = getattr(cand, attr)
                break
        if layers is not None: break
    # deeper search
    if layers is None:
        for name, mod in model.named_modules():
            if name.endswith("layers") and hasattr(mod, "__len__"):
                layers = mod
                print("Found layers at", name)
                break

    if layers is not None:
        print(f"\nNum layers: {len(layers)}")
        layer_types = None
        if text_cfg is not None:
            layer_types = getattr(text_cfg, "layer_types", None)
        per_layer = []
        for i, L in enumerate(layers):
            n = sum(p.numel() for p in L.parameters())
            lt = layer_types[i] if (layer_types and i < len(layer_types)) else "?"
            per_layer.append((i, lt, n))
            print(f"  Layer {i:2d} [{lt:20s}] params={n/1e6:8.2f} M")
        # save (budget block filled in below once avg/fixed are known)
        pass
    else:
        print("Could not locate layers; dumping top-level modules:")
        for name, mod in model.named_children():
            print("  ", name, type(mod).__name__)

    # layer budget calc: target 1.0-1.15B. Fixed costs: embeddings/vision/etc.
    # Estimate: per text layer ~? and fixed ~ (total - 32*per_layer_avg)
    if layers is not None:
        avg_layer = sum(n for _,_,n in per_layer)/len(per_layer)
        print(f"\nAvg per-layer params: {avg_layer/1e6:.2f} M")
        # fixed = total - sum text layer params
        text_layer_params = sum(n for _,_,n in per_layer)
        fixed = total - text_layer_params
        print(f"Fixed (non-text-layer) params: {fixed/1e6:.2f} M")
        # how many layers to hit 1.0B? (integer k, exact feasibility check)
        LO, HI = 0.95e9, 1.20e9
        table = []
        for k in range(len(per_layer) + 1):
            p = fixed + k * avg_layer
            table.append({"layers": k, "params": int(p), "in_range": bool(LO <= p <= HI)})
        feasible = [r["layers"] for r in table if r["in_range"]]
        for target in (0.95e9, 1.0e9, 1.10e9, 1.15e9, 1.20e9):
            k = (target - fixed) / avg_layer
            print(f"  target {target/1e9:.2f}B -> ~{k:.2f} text layers (avg width)")
        print(f"  feasible integer layer counts in [0.95B,1.20B]: {feasible}")
        note = None
        if not feasible:
            note = "layer pruning alone CANNOT hit the target band"
        elif max(feasible) <= 2:
            note = ("layer pruning alone only reaches the band at <=2 kept layers "
                    "(fixed/embedding+vision cost dominates); needs width/vocab/vision compression")
        if note:
            print("  !! " + note)
        with open("layer_budget.json", "w") as f:
            json.dump({
                "per_layer": per_layer,
                "total": total,
                "budget": {
                    "fixed_params": int(fixed),
                    "avg_layer_params": int(avg_layer),
                    "target_range": [int(LO), int(HI)],
                    "table": table,
                    "feasible_layer_counts": feasible,
                    "note": note,
                },
            }, f, indent=2)
        print("Saved layer_budget.json")

    del model; gc.collect()
    print("\nDone.")

if __name__ == "__main__":
    main()
