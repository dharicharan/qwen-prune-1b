"""Phase 2: Block Influence / L2 representation delta profiling."""
import os, sys, json, gc, argparse
os.environ.setdefault("OMP_NUM_THREADS", "6")
os.environ.setdefault("MKL_NUM_THREADS", "6")

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModelForImageTextToText

def load(model_path):
    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    try:
        model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16, device_map="cpu", low_cpu_mem_usage=True, trust_remote_code=True)
    except Exception:
        model = AutoModelForImageTextToText.from_pretrained(model_path, dtype=torch.bfloat16, device_map="cpu", low_cpu_mem_usage=True, trust_remote_code=True)
    model.eval()
    return tok, model

def find_layers(model):
    for attr in ["model", "language_model", "text_model"]:
        if hasattr(model, attr):
            m = getattr(model, attr)
            for a in ["layers", "h", "blocks"]:
                if hasattr(m, a):
                    return getattr(m, a)
    for name, mod in model.named_modules():
        if name.endswith("layers") and hasattr(mod, "__len__") and len(mod) > 0:
            return mod
    return None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_path")
    args = ap.parse_args()

    tok, model = load(args.model_path)
    layers = find_layers(model)
    assert layers is not None, "layers not found"
    nL = len(layers)
    print("num layers", nL)

    # calibration texts
    calib = []
    with open("data/code_calib.jsonl", encoding="utf-8") as f:
        for line in f:
            o = json.loads(line)
            if o.get("split") == "calib":
                calib.append(o["text"])

    # storage for metrics
    cos_sums = [0.0]*nL
    l2_sums = [0.0]*nL
    counts = [0]*nL

    # hooks
    inputs_store = {}
    outputs_store = {}
    def make_hook(i):
        def pre_hook(mod, inp):
            x = inp[0] if isinstance(inp, tuple) else inp
            inputs_store[i] = x.detach()
        def post_hook(mod, inp, out):
            y = out[0] if isinstance(out, tuple) else out
            outputs_store[i] = y.detach()
        return pre_hook, post_hook

    handles = []
    for i, L in enumerate(layers):
        pre, post = make_hook(i)
        handles.append(L.register_forward_pre_hook(pre))
        handles.append(L.register_forward_hook(post))

    with torch.no_grad():
        for text in calib:
            ids = tok(text, return_tensors="pt", truncation=True, max_length=256).input_ids
            inputs_store.clear(); outputs_store.clear()
            try:
                model(ids)
            except Exception as e:
                print("forward err", e)
                continue
            for i in range(nL):
                if i not in inputs_store or i not in outputs_store:
                    continue
                hi = inputs_store[i].float()
                ho = outputs_store[i].float()
                # flatten batch/seq
                a = hi.reshape(-1, hi.shape[-1])
                b = ho.reshape(-1, ho.shape[-1])
                # align seq lengths (output may differ? usually same)
                m = min(a.shape[0], b.shape[0])
                a = a[:m]; b = b[:m]
                cos = F.cosine_similarity(a, b, dim=-1)  # [m]
                avg_cos = cos.mean().item()
                bi = 1.0 - avg_cos
                l2 = (b - a).norm(dim=-1).mean().item() / (a.norm(dim=-1).mean().item() + 1e-8)
                cos_sums[i] += bi
                l2_sums[i] += l2
                counts[i] += 1

    for h in handles:
        h.remove()

    scores = []
    for i in range(nL):
        c = max(counts[i], 1)
        scores.append({
            "layer": i,
            "BI": cos_sums[i]/c,
            "L2_delta": l2_sums[i]/c,
            "n_samples": counts[i],
        })
    # rank by BI desc
    ranked = sorted(scores, key=lambda x: -x["BI"])
    with open("bi_scores.json", "w") as f:
        json.dump({"scores": scores, "ranked_by_BI": [s["layer"] for s in ranked]}, f, indent=2)
    print("\nLayer  BI       L2_delta")
    for s in scores:
        print(f"{s['layer']:5d}  {s['BI']:.4f}   {s['L2_delta']:.4f}")
    print("\nRanked by BI (desc):", [s["layer"] for s in ranked])
    del model; gc.collect()

if __name__ == "__main__":
    main()
