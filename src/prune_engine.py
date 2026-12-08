"""Structural pruning engine: depth subset + FFN intermediate-width pruning.

Builds a text-only ``Qwen3_5ForCausalLM`` from the multimodal checkpoint:

* the vision tower (333.5 M) and the MTP head are dropped, leaving the tied
  embedding (635.7 M) as the only fixed cost;
* only the ``--kept`` text layers survive, with ``config.layer_types`` rewritten
  so DeltaNet / full-attention routing stays consistent;
* each surviving layer keeps the top ``--ffn-width`` FFN neurons, ranked by the
  activation-magnitude score produced by ``src/profile_acts.py``
  (``gate_proj``/``up_proj`` rows and ``down_proj`` columns sliced together).

Weights are read straight from the safetensors shards, so peak RAM is the target
model plus one source tensor (the 9.3 GB source model is never instantiated).
"""
import os, sys, json, gc, argparse

os.environ.setdefault("OMP_NUM_THREADS", "6")
os.environ.setdefault("MKL_NUM_THREADS", "6")

import torch
from safetensors import safe_open
from transformers import AutoConfig, AutoTokenizer, Qwen3_5TextConfig, Qwen3_5ForCausalLM

SRC = "C:/models/qwen3.5-4b"
FULL_INTER = 9216


# --------------------------------------------------------------------------- #
# checkpoint access
# --------------------------------------------------------------------------- #
class Shards:
    def __init__(self, src):
        self.src = src
        idx_path = os.path.join(src, "model.safetensors.index.json")
        if os.path.exists(idx_path):
            with open(idx_path) as f:
                self.weight_map = json.load(f)["weight_map"]
            self.multi = True
        else:
            self.weight_map = None
            self.multi = False
            self.single = os.path.join(src, "model.safetensors")
        self.handles = {}
        self.header = {}
        if self.multi:
            for shard in sorted(set(self.weight_map.values())):
                with safe_open(os.path.join(src, shard), framework="pt", device="cpu") as f:
                    for k in f.keys():
                        self.header[k] = f.get_slice(k).get_shape()
        else:
            with safe_open(self.single, framework="pt", device="cpu") as f:
                for k in f.keys():
                    self.header[k] = f.get_slice(k).get_shape()

    def _handle(self, name):
        path = os.path.join(self.src, self.weight_map[name]) if self.multi else self.single
        if path not in self.handles:
            self.handles[path] = safe_open(path, framework="pt", device="cpu")
        return self.handles[path]

    def get(self, name):
        return self._handle(name).get_tensor(name)

    def close(self):
        for h in self.handles.values():
            try:
                h.__exit__(None, None, None)
            except Exception:
                pass
        self.handles.clear()


def numel(shape):
    n = 1
    for d in shape:
        n *= d
    return n


def predict_params(shards, kept, width):
    """Exact parameter count of the model this config will produce."""
    hidden = shards.header["model.language_model.embed_tokens.weight"][1]
    total = 0
    for k, shape in shards.header.items():
        if k in ("model.language_model.embed_tokens.weight", "model.language_model.norm.weight"):
            total += numel(shape)
    for i in kept:
        mlp = 0
        for k, shape in shards.header.items():
            if k.startswith(f"model.language_model.layers.{i}.mlp."):
                mlp += numel(shape)
        layer_total = sum(numel(s) for k, s in shards.header.items()
                          if k.startswith(f"model.language_model.layers.{i}."))
        total += layer_total - mlp + 3 * hidden * width
    return total


# --------------------------------------------------------------------------- #
# neuron selection
# --------------------------------------------------------------------------- #
def load_neuron_choice(scores_path, kept, width):
    with open(scores_path) as f:
        data = json.load(f)
    per_layer = {d["layer"]: d for d in data["per_layer"]}
    out = {}
    for i in kept:
        score = torch.tensor(per_layer[i]["score"], dtype=torch.float32)
        if width >= score.numel():
            out[i] = torch.arange(score.numel())
        else:
            # top-width by score, ascending index order so slicing is canonical
            out[i] = torch.sort(torch.topk(score, width).indices).values
    return out


# --------------------------------------------------------------------------- #
# build
# --------------------------------------------------------------------------- #
def build(src, out_dir, kept, width, scores_path, save=True):
    shards = Shards(src)
    full_cfg = AutoConfig.from_pretrained(src, trust_remote_code=True)
    text_cfg = getattr(full_cfg, "text_config", full_cfg)
    orig_types = list(getattr(text_cfg, "layer_types"))
    nL = len(orig_types)
    assert kept and all(0 <= i < nL for i in kept), f"bad kept indices for {nL} layers"
    assert len(set(kept)) == len(kept), "duplicate kept indices"
    # Hybrid-cache constraint: create_causal_mask -> Cache.get_mask_sizes raises
    # "can only be called on Attention layers" when the kept sequence holds no
    # full_attention layer at all, so every config must retain at least one.
    assert any(orig_types[i] == "full_attention" for i in kept), (
        "kept set needs >=1 full_attention layer (hybrid mask/cache path)")

    cfg = Qwen3_5TextConfig(**{k: v for k, v in text_cfg.to_dict().items()
                               if not k.startswith("_")})
    cfg.num_hidden_layers = len(kept)
    cfg.layer_types = [orig_types[i] for i in kept]
    cfg.intermediate_size = width
    cfg.tie_word_embeddings = True
    cfg.use_cache = True

    # Random init in bf16 is pathologically slow on CPU (torch generates 636M
    # normals one bf16 element at a time: >90 s), while a whole-model fp32 ->
    # bf16 cast doubles peak RAM and gets OOM-killed. So init in fp32 and cast
    # parameter by parameter, freeing each fp32 tensor as it converts.
    model = Qwen3_5ForCausalLM(cfg)
    with torch.no_grad():
        for p in model.parameters():
            p.data = p.data.to(torch.bfloat16)
    model.eval()
    print(f"instantiated {sum(p.numel() for p in model.parameters())/1e6:.1f}M params", flush=True)

    neurons = (load_neuron_choice(scores_path, kept, width)
               if width < FULL_INTER else {i: None for i in kept})

    copied = 0
    with torch.no_grad():
        for key in ("model.language_model.embed_tokens.weight", "model.language_model.norm.weight"):
            dst = key.replace("model.language_model.", "model.")
            t = shards.get(key)
            target = dict(model.named_parameters())[dst]
            assert target.shape == t.shape, f"{dst} {target.shape} != {t.shape}"
            target.copy_(t)
            copied += 1

        for j, i in enumerate(kept):
            pre = f"model.language_model.layers.{i}."
            for key, shape in shards.header.items():
                if not key.startswith(pre):
                    continue
                suffix = key[len(pre):]
                dst = f"model.layers.{j}.{suffix}"
                target = dict(model.named_parameters()).get(dst)
                if target is None:
                    raise RuntimeError(f"no destination for {dst}")
                t = shards.get(key)
                if width < FULL_INTER and suffix.startswith("mlp.") and "norm" not in suffix:
                    idx = neurons[i]
                    if suffix.endswith(("gate_proj.weight", "up_proj.weight")):
                        t = t[idx, :]
                    elif suffix.endswith("down_proj.weight"):
                        t = t[:, idx]
                if tuple(target.shape) != tuple(t.shape):
                    raise RuntimeError(f"shape mismatch {dst}: {tuple(target.shape)} vs {tuple(t.shape)}")
                target.copy_(t)
                copied += 1
                del t

    # re-tie lm_head to the embedding after dtype/shape surgery
    model.lm_head.weight = model.model.embed_tokens.weight
    assert model.lm_head.weight is model.model.embed_tokens.weight

    missing = [n for n, p in model.named_parameters() if p.numel() == 0]
    assert not missing, missing
    params = sum(p.numel() for p in model.parameters())
    dtypes = {str(p.dtype) for p in model.parameters()}
    assert dtypes == {"torch.bfloat16"}, dtypes

    manifest = {
        "source": src,
        "kept_layers": kept,
        "num_layers": len(kept),
        "layer_types": cfg.layer_types,
        "intermediate_size": width,
        "fixed_embedding_params": int(cfg.vocab_size * cfg.hidden_size),
        "params": int(params),
        "tensors_copied": copied,
        "vision_tower_dropped": True,
        "mtp_head_dropped": True,
    }
    print(f"built: layers={len(kept)} ffn_width={width} params={params/1e6:.2f}M "
          f"dtypes={sorted(dtypes)} copied={copied}", flush=True)

    if save:
        os.makedirs(out_dir, exist_ok=True)
        model.save_pretrained(out_dir, safe_serialization=True, max_shard_size="4GB")
        tok = AutoTokenizer.from_pretrained(src, trust_remote_code=True)
        tok.save_pretrained(out_dir)
        with open(os.path.join(out_dir, "prune_manifest.json"), "w") as f:
            json.dump(manifest, f, indent=2)
        print("saved", out_dir, flush=True)

    del model; gc.collect()
    shards.close()
    return manifest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kept", required=True, help="comma-separated source layer indices")
    ap.add_argument("--out", default=None)
    ap.add_argument("--ffn-width", type=int, default=FULL_INTER)
    ap.add_argument("--ffn-scores", default="ffn_scores.json")
    ap.add_argument("--src", default=SRC)
    ap.add_argument("--dry-run", action="store_true", help="print predicted params, build nothing")
    args = ap.parse_args()

    kept = [int(x) for x in args.kept.split(",")]
    if args.dry_run:
        shards = Shards(args.src)
        p = predict_params(shards, kept, args.ffn_width)
        shards.close()
        print(f"PREDICTED_PARAMS_M: {p/1e6:.2f}  layers={len(kept)} width={args.ffn_width}")
        return
    assert args.out, "--out is required unless --dry-run"
    build(args.src, args.out, kept, args.ffn_width, args.ffn_scores)


if __name__ == "__main__":
    main()
