# Mali Small Ruminant Phenotypic Characterization Platform

A Python and Streamlit research application for phenotypic characterization and body-weight estimation in Mali indigenous sheep and goats.

## Current scope

- Dashboard overview and dataset summaries
- Species-specific body-weight estimation (published equation and trained ML models)
- Population characterization
- Phenotypic diversity summaries
- Statistical comparisons
- Multivariate analysis (PCA and clustering)
- Machine-learning population classification
- Scientific reporting and exports

Conservation intelligence and genomic intelligence are intentionally excluded from this application scope.

## Run locally

```bash
pip install -r requirements_streamlit.txt
streamlit run streamlit_app.py
```

The cleaned animal-level workbook is not committed by default. Place an authorized local copy at `data/mali_data.xlsx` if required by the analytical modules. Model artefacts may be included in `models/`.

## Deployment

This repository is structured for local Streamlit testing first. Configure Streamlit Community Cloud to use `streamlit_app.py` once the project files and dependency manifest have been committed.

## Research caveat

Model performance is based on internal validation described in the accompanying model documentation. External validation is required before operational livestock-management use.
