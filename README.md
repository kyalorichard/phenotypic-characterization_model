# Mali Small Ruminant Phenotypic Characterization and Body-Weight AI

Research platform for phenotypic characterization of Mali sheep and goats, with species-specific body-weight estimation.

## Deployment architecture

- **Streamlit:** interactive frontend and population/phenotypic analytics.
- **FastAPI:** independent inference service for body-weight predictions.
- **Hugging Face Hub:** versioned storage for the four trained model artefacts.

See [api/README.md](api/README.md) for API setup, deployment instructions, model repository layout and environment variables.

## Model variants

- Goat — heart girth only
- Goat — multi-morphometric (heart girth, rump height and withers height)
- Sheep — heart girth only
- Sheep — multi-morphometric (heart girth, rump height and withers height)

The published species-specific heart-girth equations remain available as benchmark methods in the Streamlit application.

## Run the Streamlit frontend

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

Configure `BODY_WEIGHT_API_URL` in Streamlit environment variables or secrets to point to the deployed FastAPI service, for example `https://your-api.onrender.com`. Without this setting, the published-equation method remains available while ML predictions require the API.

## Run the API locally

```bash
pip install -r requirements-api.txt
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

See the API's interactive documentation at `/docs`.

## Model artefacts and reproducibility

The API reads the model repository configured by `HF_MODEL_REPO_ID` and optionally `HF_MODEL_REVISION`. Set `HF_TOKEN` as a hosting secret only when the Hugging Face model repository is private. Never commit access tokens.

The current model evaluation is based on one farmer-grouped 80/20 holdout. It is not external validation. Sheep test sample size is limited. Predictions are decision support and should not replace calibrated weighing scales.

## Data

The source workbook is not required by the FastAPI inference service. Keep research data access and model distribution permissions separate; do not publish identifiable or restricted source data in a public model repository.
