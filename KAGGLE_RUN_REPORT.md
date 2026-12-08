# Qwen3.5-4B -> 1B structural-pruning run (Kaggle GPU)

- Model ID: Qwen/Qwen3.5-4B
- Candidate tag: k0
- Kept layers: 0,1,2,3,28,29,30,31
- FFN width requested: 3840
- FFN width actual: 9216
- Build out dir: /kaggle/working/k0

## Model

- params: 1,197,912,704
- layers: 8
- layer_types: ['linear_attention', 'linear_attention', 'linear_attention', 'full_attention', 'linear_attention', 'linear_attention', 'linear_attention', 'full_attention']
- intermediate_size: 3840
- fixed_embedding_params: 635,699,200
- vision_tower_dropped: True
- mtp_head_dropped: True
- tensors_copied: 108
- build_notes: FFN sliced to 3840 using bundled ffn_scores.json (path=/content/qwen-prune-1b/kaggle_run/ffn_scores.json)

## Evaluation (real, on code_calib.jsonl val split)

- PARAMS_M: 1197.91
- PEAK_RAM_GB: 2.943
- TOKENS_PER_SEC: 4.09
- VAL_LOSS: 9.829886
- VAL_PPL: 18580.8438
- SYNTAX_PASS_RATE: 0.0

## Baseline reference (frozen, local CPU eval)

- VAL_LOSS: 0.267800
- VAL_PPL: 1.3071
- PEAK_RAM_GB: 9.86
- TOKENS_PER_SEC: 0.99
- SYNTAX_PASS_RATE: not measured (CPU cost)

## Interpretation

Quality collapsed again: val loss far above baseline. Likely subset/slicing issue, not compute.

Run completed at: 2026-12-08 11:51:49 UTC