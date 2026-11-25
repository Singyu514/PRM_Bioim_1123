# Diabetic-retinopathy screening - team Bioim

Computer-Aided Medical Diagnostics (MPA-PRM) · FEEC BUT · 2026/27 · Application III, image analysis

**Team:** Bioim · **Machine:** team11 (aui-team11)

This repository provides an automated triaging pipeline for regional tele-screening of diabetic retinopathy (DR). Retinal fundus photographs are screened to identify patients needing ophthalmological referral (DR grade $\ge 2$, moderate or worse), route routine screening candidates (`no_refer`), and flag clinically ungradable images for human evaluation.

## Setup

The one command that sets up the environment from this repository (copied word for word):

```bash
uv sync
```

## Predict

The one command that runs the pipeline on a new batch:

```bash
uv run python predict.py <images folder> <metadata.csv> <predictions.csv>
```

Tried on the twelve images of the export's smoke file before the last push:

```bash
uv run python predict.py /data/export/images /data/export/smoke_metadata.csv smoke.csv
```

## Training

To retrain the complete referral classification model on the audited dataset:

```bash
uv run python train.py --epochs 10 --seed 42
```

Training runs in approximately 2 to 3 minutes on the RTX 2080 GPU, utilizing AdamW optimization, cosine learning rate scheduling, and data augmentations (flips, slight rotations, color jitter).

## Hyperparameter search

The one command that reruns the systematic hyperparameter search over learning rate, weight decay, dropout, decision threshold, and batch size using Tree-structured Parzen Estimator (Optuna TPE):

```bash
uv run python tune.py --seed 0
```

Trials and performance metrics are logged in `hpo/trials.csv`.

## Files

| file | what |
|---|---|
| `check_handin.py` | Verification suite for submission compliance |
| `data_table.csv` | Full audit of all 1826 images across clinics A, B, and C with partition assignment and exclusion rationales |
| `expected.csv` | Expected patient-level sensitivity, specificity, and screening PPV with 95% confidence intervals |
| `hpo/trials.csv` | Logged hyperparameter optimization trials and validation metrics |
| `report.md` | Formal clinical evaluation report for the programme board following the CLAIM checklist |
| `src/` | Modular source code: quality filter, dataset loader, model definition |
| `figures/` | Figures, ROC curves, HPO history, and clinical confusion matrix |

## Acknowledgement

Computational resources were provided by the e-INFRA CZ project (ID:90254), supported by the
Ministry of Education, Youth and Sports of the Czech Republic: the GPU machine of the session was
lent free of charge by the [e-INFRA CZ](https://www.e-infra.cz/en) cloud
([MetaCentrum](https://www.metacentrum.cz/), Brno OpenStack site).
