# Mali Small Ruminant Intelligence Platform — Streamlit

A modular research application based on the approved dashboard mockup and the uploaded Mali small-ruminant phenotypic research notebook.

## Run locally

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate

pip install -r requirements_streamlit.txt
streamlit run streamlit_app.py
```

The application opens at `http://localhost:8501`.

## Project structure

```text
mali_body_weight_ai/
├── streamlit_app.py
├── requirements_streamlit.txt
├── README_STREAMLIT.md
├── data/
│   └── mali_data.xlsx
├── models/
│   ├── goat_heart_girth.joblib
│   ├── goat_multi_morphometric.joblib
│   ├── sheep_heart_girth.joblib
│   ├── sheep_multi_morphometric.joblib
│   └── model_metadata.json
└── outputs/
    ├── holdout_metrics.csv
    ├── published_baseline_metrics.csv
    └── holdout_predictions.csv
```

## Included functionality

- Research overview and dataset quality snapshot.
- Body-weight prediction using published species-specific exponential equations and trained ML pipelines.
- Model performance and published-equation benchmark comparison.
- Population composition, district/village cross-tabulations and GPS sampling map where coordinates exist.
- Quantitative phenotype distributions and bootstrap confidence intervals.
- Qualitative phenotype richness, Shannon, Simpson and Pielou diversity summaries.
- Kruskal–Wallis group comparisons with Benjamini–Hochberg FDR adjustment and approximate epsilon-squared effect sizes.
- PCA, loadings, K-means clustering, silhouette score and reported-population/cluster cross-tabulation.
- Exploratory cross-validated population classification using Logistic Regression, Random Forest, Extra Trees and SVM.
- Explicitly provisional phenotypic conservation-priority screening index.
- Genomic-input readiness page; actual genotype QC, population genomics, selection scans and GWAS are not yet implemented.
- CSV and JSON exports for key outputs and dataset quality metadata.

## Data and scientific notes

The application ships with the cleaned 474-record workbook (372 goats and 102 sheep) in `data/mali_data.xlsx`. The notebook uploaded with this project identifies itself as version 7 and describes an earlier 206-animal, 51-variable consolidation. The Streamlit application follows its research-question structure and analytical themes while loading the newer 474-record workbook. It does not claim to have re-executed every notebook cell or reproduced every high-impact publication extension.

Body-weight model evaluation metrics are from one farmer-grouped holdout; the sheep test subset is small (14 animals). They are not external validation. The app retains the published heart-girth equations as benchmarks. Do not treat the provisional conservation score as a formal genetic conservation ranking. Phenotypic structure is not genomic structure. Genomic analyses require genotype data and dedicated QC workflows.

## Deployment

For Streamlit Community Cloud, push this folder's contents to a GitHub repository and select `streamlit_app.py` as the app entry point. Keep the workbook and model artefacts in the repository only if their sharing is authorized. For sensitive animal/farmer data, use private repository and hosting access controls or remove the raw workbook and connect an appropriately secured data source.
