# Diabetic-retinopathy screening - team <name>

Computer-Aided Medical Diagnostics (MPA-PRM) · FEEC BUT · 2026/27 · Application III, image analysis

**Members:** <name (GitHub username)>, ... · **Machine:** <team01 ...>

<!-- The repository is private; ChmelJ is a collaborator. At 17:00 the default branch is cloned:
     that clone is the hand-in. -->

<What the software does, in two or three sentences.>

## Setup

The one command that sets up the environment from this repository (we copy it word for word):

```bash
uv sync
```

## Predict

The one command that runs the pipeline on a new batch (we copy it word for word and put the
paths in):

```bash
uv run python predict.py <images folder> <metadata.csv> <predictions.csv>
```

Tried on the twelve images of the export's smoke file before the last push:

```bash
uv run python predict.py /data/export/images /data/export/smoke_metadata.csv smoke.csv
```

## Training

How to rebuild the model from the export, step by step (commands, seeds, how long it takes).

## Hyperparameter search

The one command that reruns the search (seed, number of trials, how long it takes), what it
tunes, and where the trials are logged:

```bash
uv run python tune.py --seed 0      # writes hpo/trials.csv
```

## Files

| file | what |
|---|---|
| `check_handin.py` | the check of the hand-in: run `python3 check_handin.py` before the last push |
| `data_table.csv` | every image of the export: the label we used, where we used it, why not (written by our code) |
| `expected.csv` | the results we expect on a new batch, with 95 % intervals |
| `hpo/trials.csv` | every trial of the hyperparameter search: its settings and its validation score |
| `report.md` (or `.pdf`, `.html`) | the report for the programme board |
