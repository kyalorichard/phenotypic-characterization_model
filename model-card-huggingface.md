---
license: other
library_name: scikit-learn
tags:
- livestock
- body-weight-estimation
- small-ruminants
- sheep
- goats
- mali
- regression
---

# Mali Small Ruminant Body-Weight Estimation Models

Species-specific regression pipelines for estimating live body weight of Mali goats and sheep from morphometric measurements.

## Artefacts

- `goat_heart_girth.joblib`
- `goat_multi_morphometric.joblib`
- `sheep_heart_girth.joblib`
- `sheep_multi_morphometric.joblib`
- `model_metadata.json`

## Inputs

All measurements are in centimetres.

| Species | Variant | Predictors |
|---|---|---|
| Goat | Heart girth | Heart girth |
| Goat | Multi-morphometric | Heart girth, rump height, withers height |
| Sheep | Heart girth | Heart girth |
| Sheep | Multi-morphometric | Heart girth, rump height, withers height |

## Intended use

Research and decision-support estimation. These models are specific to the Mali characterization dataset and should not be assumed to generalize to other breeds, production systems, or countries without external validation.

## Evaluation

The current release was evaluated using one 80/20 farmer-grouped holdout split with a fixed random seed. This is internal holdout evaluation, not independent external validation. Sheep sample size is limited. Consult `model_metadata.json` and the associated project documentation for limitations.

Predictions should not replace calibrated weighing scales.

## Loading

The files are scikit-learn pipelines serialized with joblib. Use only trusted model files and a compatible Python/scikit-learn environment. Do not load untrusted pickle/joblib artefacts.

## Data and privacy

The source workbook is not included in this model repository. Model artefacts do not grant rights to redistribute the underlying research dataset.
