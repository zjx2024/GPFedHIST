# GPFedHIST

Graph-guided Personalization for Federated Recommendation with Hybrid Importance Sparse Training (GPFedHIST). 

## Overview
- Hybrid importance sparse training for MLP layers (weights + activations)
- Three-stage progressive scheduling (warmup → progressive → stable)
- Compatible with GPFedRec-style graph-guided aggregation

## Environment
- Python 3.9+
- PyTorch >= 1.12

## Data
- Place dataset files under `GPFedHIST/data/<dataset>/*.dat` (follow existing data layout in the repo).

## Quick Start
Train with defaults (MovieLens-100K):

```bash
python train.py --dataset 100k --num_round 150 
```

Useful flags:
- `--use_swat True` (enable sparse MLP training)
- `--mlp_weight_sparsity`, `--mlp_activation_sparsity`
- `--warmup_rounds`, `--progressive_rounds`

## Metrics 
- HR@10, NDCG@10 are reported during evaluation.

