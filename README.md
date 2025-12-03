# sparse-vl

A compact simulator for studying visual token sparsification strategies in Vision-Language Model (VLM) inference.

## Why

Efficient multimodal serving often depends on reducing visual token load while preserving answer quality. This repo provides a reproducible CPU-only sandbox to test pruning schedules before expensive full-model runs.

## What it does

- Simulates layer-wise visual token saliency drift
- Supports `once` and `progressive` pruning schedules
- Estimates compute reduction with an attention-cost proxy
- Reports quality-retention proxy from preserved saliency
- Exports per-layer statistics to CSV

## Install

```bash
pip install -e .
```

## Quickstart

```bash
sparse-vl simulate \
  --num-layers 32 \
  --image-tokens 576 \
  --text-tokens 128 \
  --start-layer 2 \
  --prune-ratio 0.5 \
  --mode once \
  --seed 42
```

Example output:

```text
baseline_cost=15859712
pruned_cost=9295872
speedup=1.7061x
cost_reduction=41.3864%
quality_retention=0.8612
```

Export per-layer stats:

```bash
sparse-vl simulate --save-csv outputs/layer_stats.csv
```

## Notes

- `quality_retention` is a proxy signal, not benchmark accuracy.
- Use this tool for pruning-strategy design and ablation planning.

## License

MIT
