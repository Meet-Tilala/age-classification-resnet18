# Phase II — Debiasing Pipeline (final submission)

Phase II targets the dataset's spurious correlation directly. The training labels are
perfectly correlated with a confound that is *not* age; validation labels reflect true age.
A model that trusts the training labels learns the shortcut. The fix is a three-stage
pipeline that learns age semantics from a reference model and then explicitly aligns away
the confound.

## Pipeline

```
CLIP ViT-L/14 (frozen, reference only)
        │  text prototypes: "young" / "old"  →  soft pseudo-labels (T=0.05)
        │  image embeddings → cached
        ▼
Stage A — Feature distillation
   ResNet-18 + temporary projection head (512→768)
   loss = 1 − cos(proj(f_θ(x)), z_CLIP)      # align backbone to CLIP semantics
   → discard projection head, keep aligned backbone
        ▼
Stage B — MMD debiasing
   loss = soft_CE(ŷ, ỹ_CLIP) + λ · MMD²({f:ỹ=0}, {f:ỹ=1})
   multi-scale RBF kernel; λ ramped 0 → λ_max over first half of training
   → forces the two training-label groups to share a feature distribution
        ▼
Stage C — Fine-tune
   soft_CE only, very low LRs (backbone 1e-5, head 1e-4), all pseudo-labels
   → consolidate the debiased representation
```

## Why it works — and why it's bias-agnostic

- **CLIP pseudo-labels** come from image semantics via text prompts, so the age signal never
  passes through the spurious training labels.
- **MMD** measures the distance between the *feature distributions* of the two training-label
  groups — not any explicit attribute. Aligning them removes whatever confound separates the
  groups (gender, background, race, …) without ever naming it.
- **Safety guarantee:** if no bias exists the two groups are already identically distributed,
  so MMD = 0 → zero gradient → zero damage. Applying it unconditionally is always safe.

## Model (`b23cs1036.py`)

- **Backbone:** ResNet-18, `weights=None`, all conv/BN/residual layers unchanged.
- **Head (replaces FC):** `Linear(512→256) → BN → GELU → Dropout → Linear(256→64) → BN →
  GELU → Dropout → Linear(64→2)`.
- **Inference:** horizontal-flip TTA — logits of the image and its mirror are averaged.

## Results

| Checkpoint | Val Acc |
|------------|--------:|
| Best Phase I (CLIP distill) | 88.8% |
| Stage B (MMD)               | 91.79% |
| Stage C (fine-tune)         | **92.54%** |

The committed notebook runs in **demo mode** (≥10 epochs per stage) for quick end-to-end
execution; the numbers above come from the full run (A=200, B=80, C=30 epochs). The demo
run reaches ~81–84% with TTA.

## Files

| File | Purpose |
|------|---------|
| `b23cs1036.py` | Model class (`AgeClassifier`). |
| `b23cs1036.ipynb` | End-to-end notebook: CLIP pseudo-labeling → Stage A/B/C → save. |
| `b23cs1036.pth` | Trained full model, saved via `torch.save(model, ...)`. |
| `b23cs1036.pdf` | One-page report. |
| `evaluate_submission_student.py` | Official format/accuracy checker. |

## Run

```bash
pip install git+https://github.com/openai/CLIP.git      # reference model
jupyter notebook b23cs1036.ipynb

python evaluate_submission_student.py \
    --model_path b23cs1036.pth \
    --model_file b23cs1036.py \
    --data_dir ../dataset/ --valid
```

CLIP features and pseudo-labels are cached to `*.pkl` on the first run (regenerated if
missing; not tracked in git).
