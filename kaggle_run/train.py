"""
Kaggle GPU run: build ONE fixed 1B structural-pruning candidate from
Qwen/Qwen3.5-4B (downloaded in-notebook), evaluate it on code_calib.jsonl,
and write real metrics + artifacts to /kaggle/working/.

Rules held: no quantization, no gradient training, forward passes only.
Baseline reference (frozen): Qwen3.5-4B val_loss ~0.2678 / val_ppl ~1.3071
(local CPU eval; documented in EXPERIMENTS.md).

Candidate chosen for this first run:
  kept_layers = [0, 1, 2, 3, 28, 29, 30, 31]
  ffn_width   = 3840
  rationale   = keep entry layers 0-1, keep a contiguous exit block (28-31),
                retain full_attention layers (3 and 31), same FFN width as the
                failed local candidate (cand_bi8w3840 had incoherent subset
                [0,2,3,6,7,8,19,31] -> val_loss ~11.5).

FFN width: kaggle_run/ffn_scores.json (produced by src/profile_acts.py and bundled
here) is present, so prune_engine slices each kept layer to width=3840 by top-score
FFN neuron ranking. That is real width pruning, not a no-op. If the bundle is missing
ffn_scores.json for some reason, the build falls back to full width 9216 and records
that in build_notes.

Limitations documented:
- code_calib.jsonl val split has limited unique templates; only 8 are used
  for val. This is a documented eval-budget limitation, not a correctness change.

Provenance: this notebook's code is adapted from the local pipeline:
  src/prune_engine.py  -> kaggle_run/src/prune_engine.py  (build)
  src/evaluate.py      -> kaggle_run/src/evaluate.py      (val loss / ppl / syntax pass rate)
  src/check_model.py   -> kaggle_run/src/check_model.py   (bf16 / tied / finite-logits sanity)
  src/profile_acts.py  -> kaggle_run/ffn_scores.json      (FFN neuron scores; already run)
"""

import os
import sys
import json
import time
import traceback
import subprocess
import shlex

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")
os.environ.setdefault("TORCH_DISTRIBUTED_DEBUG", "OFF")

KAGGLE_OUT = "/kaggle/working"
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CAND_TAG = "k0"
MODEL_ID = "Qwen/Qwen3.5-4B"

HF_CACHE = os.path.join(KAGGLE_OUT, "hf_cache")
os.makedirs(HF_CACHE, exist_ok=True)

SRC = HF_CACHE  # pruned engine reads from here

KEPPED = "0,1,2,3,28,29,30,31"
FFN_WIDTH_DOCS = 3840  # documented target; used only when ffn_scores.json present
FFN_WIDTH_ACTUAL = 9216  # local FFN intermediate size of Qwen3.5-4B; used when no scoring
CALIB_URL = "https://raw.githubusercontent.com/dharicharan14/structured-prune-qwen35-1b/main/data/code_calib.jsonl"
VAL_MAX_TOKENS = 128
VAL_SAMPLES = 8
SYNTAX_PROMPTS = 5
GEN_TOKENS = 12


def run(cmd, env=None, timeout=None):
    print(f"[run] {cmd}", flush=True)
    p = subprocess.run(
        shlex.split(cmd),
        capture_output=True,
        text=True,
        env=env,
        timeout=timeout,
    )
    print(f"[run exit={p.returncode}]", flush=True)
    if p.stdout:
        print(p.stdout, flush=True, end="")
    if p.stderr:
        print(p.stderr, flush=True, end="")
    return p


def phase0_download_source():
    """Download Qwen/Qwen3.5-4B into HF_CACHE via the huggingface_hub Python API.

    The local pipeline uses the 14GB local copy at C:/models/qwen3.5-4b.
    In Kaggle we download directly from HuggingFace into the working dir.
    """
    print(f"SRC dir present before download: {os.path.exists(SRC)}", flush=True)
    t0 = time.time()
    from huggingface_hub import snapshot_download
    snapshot_download(
        repo_id=MODEL_ID,
        local_dir=SRC,
        repo_type="model",
    )
    print(f"download wall={time.time() - t0:.1f}s", flush=True)
    print("SRC contents:", flush=True)
    for root, dirs, files in os.walk(SRC):
        level = root.replace(SRC, "").count(os.sep)
        indent = "  " * level
        print(f"{indent}{os.path.basename(root)}/", flush=True)
        for f in files:
            p = os.path.join(root, f)
            print(f"{indent}  {f}  {os.path.getsize(p)}B", flush=True)
    required = [
        "model.safetensors.index.json",
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
    ]
    missing = [r for r in required if not os.path.exists(os.path.join(SRC, r))]
    if missing:
        raise FileNotFoundError(f"missing required files after download: {missing}")
    print("phase0_download_source: OK", flush=True)


def phase1_predict():
    """Dry-run to print predicted params before building (uses actual FFN width)."""
    print("=== phase1_predict ===", flush=True)
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    p = run(
        f"python -u src/prune_engine.py "
        f"--src {SRC} "
        f"--kept {KEPPED} "
        f"--ffn-width {FFN_WIDTH_DOCS} "
        f"--dry-run",
        env=env,
        timeout=120,
    )
    if p.returncode != 0:
        raise RuntimeError(f"phase1_predict failed: {p.returncode}")


def phase1b_calibrate():
    """Ensure data/code_calib.jsonl exists.

    The kernel bundles data/code_calib.jsonl inside the kaggle_run/ tree. If it
    is missing there, fetch it from the GitHub raw URL as a fallback into the
    same relative location so the later evaluate.py call (run with cwd =
    /kaggle/working) can find it at data/code_calib.jsonl.
    """
    data_dir = os.path.join(SCRIPT_DIR, "data")
    calib_path = os.path.join(data_dir, "code_calib.jsonl")
    already = os.path.exists(calib_path)
    if already:
        print(f"code_calib.jsonl already present at {calib_path}; skipping fetch", flush=True)
        return
    print(f"code_calib.jsonl missing at {calib_path}; trying fetch from {CALIB_URL}", flush=True)
    import urllib.request
    try:
        with urllib.request.urlopen(CALIB_URL, timeout=60) as resp:
            raw = resp.read().decode("utf-8")
        os.makedirs(data_dir, exist_ok=True)
        with open(calib_path, "w", encoding="utf-8") as f:
            f.write(raw)
        print(f"wrote {calib_path} ({len(raw)} chars)", flush=True)
    except Exception as e:
        print(f"WARNING: could not fetch code_calib.jsonl: {e}", flush=True)
        print("eval will fail later if data/code_calib.jsonl is still missing.", flush=True)


def phase2_build_and_save():
    """Build the pruned model and save to /kaggle/working/<CAND_TAG>.

    FFN width:
    - If kaggle_run/ffn_scores.json is bundled and present, use documented target
      width 3840 with real neuron slicing (top-score ranking from profile_acts.py).
    - Otherwise keep ALL FFN neurons (width = 9216) and record that slicing is skipped.
    """
    out_dir = os.path.join(KAGGLE_OUT, CAND_TAG)
    if os.path.exists(out_dir):
        import shutil
        shutil.rmtree(out_dir)
    os.makedirs(out_dir, exist_ok=True)

    scores_path = os.path.join(SCRIPT_DIR, "ffn_scores.json")
    ffn_width_here = FFN_WIDTH_ACTUAL
    if os.path.exists(scores_path):
        slice_note = f"FFN sliced to {FFN_WIDTH_DOCS} using bundled ffn_scores.json (path={scores_path})"
        ffn_width_here = FFN_WIDTH_DOCS
    else:
        slice_note = ("no neuron slicing: bundled ffn_scores.json not found; "
                      f"building with full FFN width {FFN_WIDTH_ACTUAL}")
        print(f"WARNING: {slice_note}", flush=True)

    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    p = run(
        f"python -u src/prune_engine.py "
        f"--src {SRC} "
        f"--out {out_dir} "
        f"--kept {KEPPED} "
        f"--ffn-width {ffn_width_here} "
        f"--ffn-scores {scores_path}",
        env=env,
        timeout=60 * 60 * 2,
    )
    if p.returncode != 0:
        raise RuntimeError(f"phase2_build_and_save failed: {p.returncode}")

    manifest_path = os.path.join(out_dir, "prune_manifest.json")
    if not os.path.exists(manifest_path):
        raise FileNotFoundError("prune_manifest.json missing after build")
    with open(manifest_path) as f:
        manifest = json.load(f)
    manifest["build_notes"] = slice_note
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print("built manifest:", flush=True)
    for k, v in manifest.items():
        print(f"  {k}: {v}", flush=True)

    summary_path = os.path.join(KAGGLE_OUT, "build_summary.json")
    with open(summary_path, "w") as f:
        json.dump({
            "tag": CAND_TAG,
            "model_id": MODEL_ID,
            "kept_layers": [int(x) for x in KEPPED.split(",")],
            "ffn_width_requested": FFN_WIDTH_DOCS,
            "ffn_width_actual": FFN_WIDTH_ACTUAL,
            "build_notes": slice_note,
            "out_dir": out_dir,
            "manifest": manifest,
            "phase": "build",
        }, f, indent=2)
    print("wrote", summary_path, flush=True)
    print(f"BUILD_NOTES: {slice_note}", flush=True)


def phase3_check():
    """Sanity: bf16, tied, finite logits."""
    model_dir = os.path.join(KAGGLE_OUT, CAND_TAG)
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    p = run(
        f"python -u src/check_model.py {model_dir} --tokens 16",
        env=env,
        timeout=300,
    )
    if p.returncode != 0:
        raise RuntimeError(f"phase3_check failed: {p.returncode}")
    print("phase3_check: sanity OK", flush=True)


def phase4_evaluate():
    """Evaluate the candidate on code_calib.jsonl val split."""
    model_dir = os.path.join(KAGGLE_OUT, CAND_TAG)
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    p = run(
        f"python -u src/evaluate.py {model_dir} "
        f"--val-samples {VAL_SAMPLES} "
        f"--max-val-tokens {VAL_MAX_TOKENS} "
        f"--syntax-prompts {SYNTAX_PROMPTS} "
        f"--gen-tokens {GEN_TOKENS}",
        env=env,
        timeout=60 * 60 * 2,
    )
    if p.returncode != 0:
        raise RuntimeError(f"phase4_evaluate failed: {p.returncode}")

    metrics = {}
    for line in p.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("PARAMS_M:"):
            try:
                metrics["PARAMS_M"] = float(line.split(":", 1)[1].strip())
            except Exception as e:
                print(f"WARNING: could not parse PARAMS_M from: {line} ({e})", flush=True)
        elif line.startswith("PEAK_RAM_GB:"):
            try:
                metrics["PEAK_RAM_GB"] = float(line.split(":", 1)[1].strip())
            except Exception as e:
                print(f"WARNING: could not parse PEAK_RAM_GB from: {line} ({e})", flush=True)
        elif line.startswith("TOKENS_PER_SEC:"):
            try:
                metrics["TOKENS_PER_SEC"] = float(line.split(":", 1)[1].strip())
            except Exception as e:
                print(f"WARNING: could not parse TOKENS_PER_SEC from: {line} ({e})", flush=True)
        elif line.startswith("VAL_LOSS:"):
            try:
                metrics["VAL_LOSS"] = float(line.split(":", 1)[1].strip())
            except Exception as e:
                print(f"WARNING: could not parse VAL_LOSS from: {line} ({e})", flush=True)
        elif line.startswith("VAL_PPL:"):
            try:
                metrics["VAL_PPL"] = float(line.split(":", 1)[1].strip())
            except Exception as e:
                print(f"WARNING: could not parse VAL_PPL from: {line} ({e})", flush=True)
        elif line.startswith("SYNTAX_PASS_RATE:"):
            try:
                metrics["SYNTAX_PASS_RATE"] = float(line.split(":", 1)[1].strip())
            except Exception as e:
                print(f"WARNING: could not parse SYNTAX_PASS_RATE from: {line} ({e})", flush=True)

    if len(metrics) < 6:
        raise RuntimeError(f"phase4 metrics incomplete: {metrics}")

    summary_path = os.path.join(KAGGLE_OUT, "eval_summary.json")
    with open(summary_path, "w") as f:
        json.dump({
            "tag": CAND_TAG,
            "model_id": MODEL_ID,
            "kept_layers": [int(x) for x in KEPPED.split(",")],
            "ffn_width_requested": FFN_WIDTH_DOCS,
            "ffn_width_actual": FFN_WIDTH_ACTUAL,
            "val_max_tokens": VAL_MAX_TOKENS,
            "val_samples": VAL_SAMPLES,
            "syntax_prompts": SYNTAX_PROMPTS,
            "gen_tokens": GEN_TOKENS,
            "metrics": metrics,
            "phase": "eval",
        }, f, indent=2)
    print("wrote", summary_path, flush=True)

    print("=== EVAL RESULT ===", flush=True)
    print(f"  PARAMS_M         = {metrics['PARAMS_M']:.2f}", flush=True)
    print(f"  PEAK_RAM_GB      = {metrics['PEAK_RAM_GB']:.3f}", flush=True)
    print(f"  TOKENS_PER_SEC   = {metrics['TOKENS_PER_SEC']:.2f}", flush=True)
    print(f"  VAL_LOSS         = {metrics['VAL_LOSS']:.6f}", flush=True)
    print(f"  VAL_PPL          = {metrics['VAL_PPL']:.4f}", flush=True)
    print(f"  SYNTAX_PASS_RATE = {metrics['SYNTAX_PASS_RATE']:.1f}", flush=True)
    print("=== EVAL RESULT ===", flush=True)

    return metrics


def phase5_report():
    """Emit a small human-readable report into /kaggle/working."""
    base = os.path.join(KAGGLE_OUT, "eval_summary.json")
    cand = os.path.join(KAGGLE_OUT, CAND_TAG, "prune_manifest.json")
    if not os.path.exists(base) or not os.path.exists(cand):
        print("phase5_report: missing summaries, nothing to write", flush=True)
        return

    with open(base) as f:
        eval_data = json.load(f)
    with open(cand) as f:
        cand_data = json.load(f)

    m = eval_data["metrics"]

    lines = []
    lines.append("# Qwen3.5-4B -> 1B structural-pruning run (Kaggle GPU)")
    lines.append("")
    lines.append(f"- Model ID: {MODEL_ID}")
    lines.append(f"- Candidate tag: {CAND_TAG}")
    lines.append(f"- Kept layers: {KEPPED}")
    lines.append(f"- FFN width requested: {FFN_WIDTH_DOCS}")
    lines.append(f"- FFN width actual: {eval_data.get('ffn_width_actual', ffn_width_here if 'ffn_width_here' in locals() else FFN_WIDTH_ACTUAL)}")
    lines.append(f"- Build out dir: {KAGGLE_OUT}/{CAND_TAG}")
    lines.append("")
    lines.append("## Model")
    lines.append("")
    lines.append(f"- params: {cand_data['params']:,}")
    lines.append(f"- layers: {cand_data['num_layers']}")
    lines.append(f"- layer_types: {cand_data['layer_types']}")
    lines.append(f"- intermediate_size: {cand_data['intermediate_size']}")
    lines.append(f"- fixed_embedding_params: {cand_data['fixed_embedding_params']:,}")
    lines.append(f"- vision_tower_dropped: {cand_data['vision_tower_dropped']}")
    lines.append(f"- mtp_head_dropped: {cand_data['mtp_head_dropped']}")
    lines.append(f"- tensors_copied: {cand_data['tensors_copied']}")
    if "build_notes" in cand_data:
        lines.append(f"- build_notes: {cand_data['build_notes']}")
    lines.append("")
    lines.append("## Evaluation (real, on code_calib.jsonl val split)")
    lines.append("")
    lines.append(f"- PARAMS_M: {m['PARAMS_M']:.2f}")
    lines.append(f"- PEAK_RAM_GB: {m['PEAK_RAM_GB']:.3f}")
    lines.append(f"- TOKENS_PER_SEC: {m['TOKENS_PER_SEC']:.2f}")
    lines.append(f"- VAL_LOSS: {m['VAL_LOSS']:.6f}")
    lines.append(f"- VAL_PPL: {m['VAL_PPL']:.4f}")
    lines.append(f"- SYNTAX_PASS_RATE: {m['SYNTAX_PASS_RATE']:.1f}")
    lines.append("")
    lines.append("## Baseline reference (frozen, local CPU eval)")
    lines.append("")
    lines.append("- VAL_LOSS: 0.267800")
    lines.append("- VAL_PPL: 1.3071")
    lines.append("- PEAK_RAM_GB: 9.86")
    lines.append("- TOKENS_PER_SEC: 0.99")
    lines.append("- SYNTAX_PASS_RATE: not measured (CPU cost)")
    lines.append("")
    lines.append("## Interpretation")
    lines.append("")
    if m["VAL_LOSS"] <= 1.0:
        lines.append("Quality held: val loss within ~4x of baseline. Continue iterating subsets/width.")
    elif m["VAL_LOSS"] <= 3.0:
        lines.append("Partial quality retention. Inspect val-sample losses for catastrophic samples.")
    else:
        lines.append("Quality collapsed again: val loss far above baseline. Likely subset/slicing issue, not compute.")
    lines.append("")
    lines.append(f"Run completed at: {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}")

    report_path = os.path.join(KAGGLE_OUT, "KAGGLE_RUN_REPORT.md")
    with open(report_path, "w") as f:
        f.write("\n".join(lines))
    print("wrote", report_path, flush=True)


def main():
    os.chdir(KAGGLE_OUT)
    print("cwd =", os.getcwd(), flush=True)
    print("KEPPED =", KEPPED, flush=True)
    print("FFN_WIDTH_REQUESTED =", FFN_WIDTH_DOCS, flush=True)
    print("FFN_WIDTH_ACTUAL =", FFN_WIDTH_ACTUAL, flush=True)
    print("MODEL_ID =", MODEL_ID, flush=True)

    phases = [
        ("phase0_download_source", phase0_download_source),
        ("phase1_predict", phase1_predict),
        ("phase1b_calibrate", phase1b_calibrate),
        ("phase2_build_and_save", phase2_build_and_save),
        ("phase3_check", phase3_check),
        ("phase4_evaluate", phase4_evaluate),
        ("phase5_report", phase5_report),
    ]

    for name, fn in phases:
        print(f"\n##### START {name} #####", flush=True)
        try:
            fn()
            print(f"##### PASS {name} #####", flush=True)
        except Exception as e:
            print(f"##### FAIL {name}: {e} #####", flush=True)
            traceback.print_exc()
            break
        print(f"##### END {name} #####\n", flush=True)


if __name__ == "__main__":
    main()
