# Mali Small Ruminant Intelligence Platform

A Python/Streamlit research application for phenotypic characterization and body-weight estimation in Mali indigenous sheep and goats.

## Modules
- Dashboard overview
- Species-specific body-weight estimation with trained ML models and published equation benchmarks
- Population characterization
- Phenotypic diversity
- Statistical comparisons
- Multivariate analysis (PCA and clustering)
- Machine-learning population classification
- Scientific reporting and exports

Conservation intelligence and genomic intelligence are intentionally excluded from this application.

## Run locally

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

The cleaned animal-level Excel workbook is intentionally not committed. Place an authorized copy at `data/mali_data.xlsx` to enable dataset-dependent analyses. Without it, the application can still load its included body-weight model artefacts; upload or add the data locally for the remaining analysis pages.

## Streamlit Community Cloud

Connect this repository to Streamlit Community Cloud and set the main file path to `streamlit_app.py`.

## Research caveat

Reported prediction metrics are from an internal farmer-group holdout. External validation is required before operational livestock-management use.
