# Age Classification on Faces — ResNet-18

A deep-learning project that classifies face photographs as **young (0)** or **old (1)**.
The hard constraint of the assignment is the backbone: a **ResNet-18 trained from scratch**
(`weights=None`) — no pretrained backbone is allowed for the final model. Foundation models
may be used *only as a reference* (e.g. for embeddings / pseudo-labels).

The interesting part of this dataset is a **spurious correlation**: the training labels are
perfectly correlated with a confound attribute that is *not* age, while the validation labels
reflect true age. A model trained naively learns the shortcut — high train accuracy, poor
generalization. This repo documents two phases of attacking that problem.

## Results

| Phase | Approach | Validation accuracy |
|-------|----------|--------------------:|
| Phase I  | ResNet-18 + CBAM attention, trained on labels | see `phase1/` |
| Phase II | CLIP-distill → MMD-debias → fine-tune (3-stage) | **92.54%** (81.3% in the reduced-epoch demo run) |

Test-Time Augmentation (horizontal-flip / multi-crop) is applied at inference.

## The two phases

### Phase I — `phase1/`
A ResNet-18 backbone augmented with a **CBAM** (Convolutional Block Attention Module:
channel + spatial attention) before the classification head. Trained directly on the
provided labels. This establishes a baseline and exposes the spurious-label problem.

### Phase II — `phase2/`  *(final submission)*
A principled **three-stage debiasing pipeline** that breaks the spurious correlation
*without ever needing to know what the confound is*:

| Stage | What it does |
|-------|--------------|
| **A — CLIP feature distillation** | Attach a temporary projection head (512→768) and align ResNet-18 features to frozen **CLIP ViT-L/14** embeddings by minimizing cosine distance. The head is discarded afterwards; the backbone keeps CLIP-aligned semantics. |
| **B — MMD debiasing** | Train backbone + head with soft cross-entropy on **CLIP text-prototype pseudo-labels** *plus* a **Maximum Mean Discrepancy** term (multi-scale RBF kernel) that forces the two training-label groups to share a feature distribution — removing the confound. MMD → 0 when no bias exists, so applying it is always safe. |
| **C — Fine-tune** | Consolidate the debiased representation at very low learning rates, no MMD. |

Why it's **bias-type agnostic**: MMD measures the distance between the two label groups'
*feature distributions*, not any explicit attribute. Whatever the confound is (gender,
background, race, …), aligning the distributions removes its effect. CLIP pseudo-labels
come from image semantics via text prompts, never from the spurious labels.

See `phase2/README.md` for the full write-up and `phase2/b23cs1036.pdf` for the one-page report.

## Repository layout

```
.
├── phase1/                         # baseline: ResNet-18 + CBAM attention
│   ├── b23cs1036.py                #   model class definition
│   ├── b23cs1036.ipynb             #   training notebook
│   └── evaluate_submission_student.py
├── phase2/                         # final: 3-stage debiasing pipeline
│   ├── b23cs1036.py                #   model class (backbone + MLP head + flip-TTA)
│   ├── b23cs1036.ipynb             #   end-to-end training notebook (stages A/B/C)
│   ├── b23cs1036.pth               #   trained full model (torch.save(model, ...))
│   ├── b23cs1036.pdf               #   one-page report
│   └── evaluate_submission_student.py
├── docs/
│   └── assignment.pdf              # original problem statement
├── requirements.txt
└── README.md
```

## Dataset

The dataset (~525 MB, 18,332 training + 134 validation images, 256×256 aligned faces)
is **not tracked** in this repo. Arrange it as:

```
dataset/
├── train/
│   ├── 0/          # 9,166 "young" images
│   └── 1/          # 9,166 "old" images
├── valid/          # 134 images (flat)
└── valid_labels.csv
```

Place a `dataset/` folder next to the notebook you want to run.

## Setup

```bash
pip install -r requirements.txt
pip install git+https://github.com/openai/CLIP.git   # Phase II only, reference model
```

## Reproduce

```bash
# Phase II — open and run end-to-end
jupyter notebook phase2/b23cs1036.ipynb

# Verify a saved model
python phase2/evaluate_submission_student.py \
    --model_path phase2/b23cs1036.pth \
    --model_file phase2/b23cs1036.py \
    --data_dir dataset/ --valid
```

> The notebooks ship with **reduced epoch counts** (demo mode, ≥10 epochs each) so they run
> end-to-end quickly. Production epoch counts (A=200, B=80, C=30) are noted inline in the config cell.

## License

MIT — see [LICENSE](LICENSE).
