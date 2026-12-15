# Mali Body-Weight Estimation API

FastAPI inference service for the four trained Mali sheep/goat body-weight models.

## Architecture

- **Hugging Face Hub:** versioned model artefacts.
- **FastAPI:** model loading, request validation and inference.
- **Streamlit:** research UI and analytical dashboards; calls this API over HTTPS.

## Model repository layout

Create a Hugging Face **Model** repository and upload these files at its root:

- `goat_heart_girth.joblib`
- `goat_multi_morphometric.joblib`
- `sheep_heart_girth.joblib`
- `sheep_multi_morphometric.joblib`
- `model_metadata.json`

Do not upload the source workbook to the model repository unless its data-sharing permissions explicitly allow public distribution.

## Environment variables

- `HF_MODEL_REPO_ID`: required when model files are not bundled locally (for example, `account/mali-body-weight-models`).
- `HF_MODEL_REVISION`: optional, defaults to `main`; use a tagged revision or commit for production reproducibility.
- `HF_TOKEN`: optional for a public model repository; required for a private repository. Store as a hosting secret, never commit it.
- `MODEL_DIR`: optional local model directory; defaults to the repository's `models/` directory.

The service checks local files first, then downloads missing artefacts from Hugging Face Hub.

## Run locally

From the repository root:

```bash
pip install -r requirements-api.txt
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

Open `/docs` for interactive API documentation.

## Endpoints

- `GET /health`
- `GET /models`
- `POST /predict/goat/heart_girth`
- `POST /predict/goat/multi_morphometric`
- `POST /predict/sheep/heart_girth`
- `POST /predict/sheep/multi_morphometric`
- `POST /predict/{species}/compare`

Example JSON:

```json
{
  "heart_girth_cm": 66,
  "rump_height_cm": 62,
  "withers_height_cm": 60
}
```

## Deployment on Render

Create a Web Service from this GitHub repository.

- Root directory: leave blank.
- Build command: `pip install -r requirements-api.txt`
- Start command: `uvicorn api.main:app --host 0.0.0.0 --port $PORT`

Add `HF_MODEL_REPO_ID` and, for a private model repository, `HF_TOKEN` under Render environment variables. Pin `HF_MODEL_REVISION` to a reviewed model commit/tag for reproducible production deployments.

## Validation and limitations

The API returns point estimates only. Existing evaluation is a single farmer-grouped holdout, not external validation. Sheep sample size is limited. Predictions are decision support and are not a replacement for calibrated weighing scales. Keep the published equations as benchmarks in the frontend.
