---
title: Mali Small Ruminant Body Weight Estimator
emoji: 🐐
colorFrom: green
colorTo: blue
sdk: gradio
sdk_version: 5.44.1
app_file: app.py
pinned: false
---

# Mali Small Ruminant Body Weight Estimator

A species-specific regression application for estimating live body weight of indigenous Mali goats and sheep from morphometric measurements.

## Model options
- Heart girth only: lowest field measurement burden.
- Three morphometric measurements: heart girth, height at rump and height at withers.

## Files
- `app.py`: Gradio application.
- `models/`: trained model pipelines and metadata.
- `outputs/`: holdout evaluation tables.
- `train.py`: reproducible model training and evaluation script.

## Local run
```bash
pip install -r requirements.txt
python app.py
```

## Retrain
Place the approved workbook at `data/mali_data.xlsx`, then run:
```bash
python train.py --data data/mali_data.xlsx
```

## Validation status
The current model release uses one 80/20 farmer-group holdout with a fixed random seed. It is an initial internal validation, not independent external validation. Sheep sample size in the test set is small. Review the technical report and data-quality notes before operational use.
