# Phase I — Baseline: ResNet-18 + CBAM

The first phase builds a solid baseline age classifier and surfaces the dataset's core
difficulty (the spurious training label).

## Model

A ResNet-18 backbone (`weights=None`, trained from scratch) with a **CBAM** attention block
inserted after the final residual stage, before pooling:

- **Channel attention** — squeeze features with both average- and max-pooling, pass each
  through a shared MLP bottleneck, sum, and gate the channels with a sigmoid.
- **Spatial attention** — concatenate channel-wise avg/max maps, convolve to a single
  spatial mask, gate with a sigmoid.
- **Head** — adaptive average pool → dropout(0.4) → `Linear(512 → 2)`.

The core ResNet-18 depth and layers are unchanged, per the assignment constraint; CBAM is
a lightweight add-on and the FC layer is the only replacement.

## Files

| File | Purpose |
|------|---------|
| `b23cs1036.py` | Model class definition (`AgeClassifier`, `CBAM`, `ChannelAttention`, `SpatialAttention`). Importable so `torch.load()` can reconstruct the model. |
| `b23cs1036.ipynb` | Training notebook. |
| `evaluate_submission_student.py` | Official format/accuracy checker. |

## Run

```bash
jupyter notebook b23cs1036.ipynb          # trains and saves the model

python evaluate_submission_student.py \
    --model_path b23cs1036.pth \
    --model_file b23cs1036.py \
    --data_dir ../dataset/ --valid
```

Expects a `dataset/` folder (see the top-level README for the layout). The trained
`.pth` weights are not tracked here to keep the repo lean.
