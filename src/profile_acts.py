"""Phase 2: Block Influence (BI) + FFN neuron importance in one forward pass.

Outputs
-------
bi_scores.json   per-layer BI / L2 delta, ranked
ffn_scores.json  per-layer FFN neuron scores (activation magnitude, weight-norm
                 scaled) used by prune_engine.py to pick which intermediate
                 neurons survive width pruning
"""
import os, sys, json, gc, time
os.environ.setdefault("OMP_NUM_THREADS", "6")
os.environ.setdefault("MKL_NUM_THREADS", "6")

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForImageTextToText

SRC = "C:/models/qwen3.5-4b"
MAX_LEN = 256


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib-samples", type=int, default=6)
    ap.add_argument("--max-len", type=int, default=256)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(SRC, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        SRC, dtype=torch.bfloat16, device_map="cpu",
        low_cpu_mem_usage=True, trust_remote_code=True,
    )
    model.eval()
    text_model = model.model.language_model
    layers = text_model.layers
    nL = len(layers)
    types = list(getattr(model.config.text_config, "layer_types"))

    calib = []
    with open("data/code_calib.jsonl", encoding="utf-8") as f:
        for line in f:
            o = json.loads(line)
            if o.get("split") == "calib":
                calib.append(o["text"])
    calib = calib[: args.calib_samples]
    print(f"layers={nL} calib={len(calib)} max_len={args.max_len}", flush=True)

    # accumulators
    bi_sum = [0.0] * nL
    l2_sum = [0.0] * nL
    act_sum = [None] * nL          # sum_t |x_tj| over tokens, per neuron
    tok_count = [0] * nL
    hidden_in = {}
    hidden_out = {}
    acts = {}

    handles = []

    def make_hooks(i):
        def pre(mod, inp):
            x = inp[0]
            hidden_in[i] = x.detach()

        def post(mod, inp, out):
            y = out[0] if isinstance(out, tuple) else out
            hidden_out[i] = y.detach()

        def down_pre(mod, inp):
            acts[i] = inp[0].detach()

        return pre, post, down_pre

    for i, L in enumerate(layers):
        pre, post, down_pre = make_hooks(i)
        handles.append(L.register_forward_pre_hook(pre))
        handles.append(L.register_forward_hook(post))
        handles.append(L.mlp.down_proj.register_forward_pre_hook(down_pre))

    # column norms of down_proj: ||W[:, j]||_2 for each intermediate neuron j
    col_norms = []
    for i, L in enumerate(layers):
        w = L.mlp.down_proj.weight.detach().float()          # [hidden, intermediate]
        col_norms.append(w.pow(2).sum(dim=0).sqrt())         # [intermediate]

    t0 = time.time()
    with torch.no_grad():
        for si, text in enumerate(calib, 1):
            ids = tok(text, return_tensors="pt", truncation=True, max_length=args.max_len).input_ids
            hidden_in.clear(); hidden_out.clear(); acts.clear()
            model(ids)
            for i in range(nL):
                if i not in hidden_in or i not in hidden_out or i not in acts:
                    continue
                a = hidden_in[i].float().reshape(-1, hidden_in[i].shape[-1])
                b = hidden_out[i].float().reshape(-1, hidden_out[i].shape[-1])
                m = min(a.shape[0], b.shape[0])
                a, b = a[:m], b[:m]
                cos = F.cosine_similarity(a, b, dim=-1).mean().item()
                bi_sum[i] += 1.0 - cos
                l2_sum[i] += ((b - a).norm(dim=-1).mean() / (a.norm(dim=-1).mean() + 1e-8)).item()
                x = acts[i].float().reshape(-1, acts[i].shape[-1]).abs().sum(dim=0)
                act_sum[i] = x if act_sum[i] is None else act_sum[i] + x
                tok_count[i] += m
            print(f"  [calib {si}/{len(calib)}] {time.time()-t0:.1f}s", flush=True)

    for h in handles:
        h.remove()

    bi = []
    for i in range(nL):
        c = max(tok_count[i], 1)
        bi.append({
            "layer": i,
            "type": types[i],
            "BI": bi_sum[i] / max(si, 1),
            "L2_delta": l2_sum[i] / max(si, 1),
        })
    ranked = [d["layer"] for d in sorted(bi, key=lambda d: -d["BI"])]

    ffn = []
    for i in range(nL):
        m = act_sum[i] / max(tok_count[i], 1)               # mean |x_j|
        score = (m * col_norms[i]).tolist()                  # activation x weight norm
        ffn.append({"layer": i, "type": types[i],
                    "act_mean": m.tolist(), "score": score,
                    "intermediate": int(m.shape[0])})

    with open("bi_scores.json", "w") as f:
        json.dump({"scores": bi, "ranked_by_BI": ranked}, f, indent=2)
    with open("ffn_scores.json", "w") as f:
        json.dump({"per_layer": ffn}, f)

    print("\nlayer type              BI      L2      score_top10_share")
    for i, d in enumerate(bi):
        s = torch.tensor(ffn[i]["score"])
        top = s.topk(min(1024, s.numel())).values.sum() / s.sum()
        print(f"{i:5d} {d['type']:18s} {d['BI']:.4f} {d['L2_delta']:.4f}  {top.item():.3f}")
    print("\nRanked by BI (desc):", ranked)
    attn = [d["layer"] for d in sorted(bi, key=lambda d: -d["BI"]) if d["type"] == "full_attention"]
    lin = [d["layer"] for d in sorted(bi, key=lambda d: -d["BI"]) if d["type"] != "full_attention"]
    print("full_attention by BI:", attn)
    print("linear_attention by BI:", lin)
    del model; gc.collect()


if __name__ == "__main__":
    main()
