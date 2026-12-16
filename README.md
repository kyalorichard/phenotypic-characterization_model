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


## Uploading and analysing a new dataset

Use the **Dataset Upload & Analysis** page in the Streamlit application. It accepts CSV and Excel files up to 25 MB. Excel users select the worksheet containing animal-level observations.

### Minimum and recommended schema

| Field | Requirement | Meaning / unit |
|---|---|---|
| `Species` | Required | `Goat` or `Sheep` |
| `Heart_Girth_cm` | Recommended for model compatibility | Heart girth in centimetres |
| `Height_Rump_cm` | Recommended for multi-morphometric model | Rump height in centimetres |
| `Height_Withers_cm` | Recommended for multi-morphometric model | Withers height in centimetres |
| `Body_Weight_kg` | Recommended for evaluation | Observed live weight in kilograms |
| `Animal_ID`, `Farmer_ID`, `Record_ID` | Recommended | Traceability and repeated-measure checks |
| `Breed_Population`, `Animal_Sex`, `District`, `Region` | Optional | Population and subgroup analysis |
| `Estimated_Age_Years` | Optional | Age in years |

The uploader recognizes common alternatives such as `species`, `heart_girth_cm`, `rump_height_cm`, `withers_height_cm`, `body_weight_kg`, `breed`, and `sex`. If two source columns map to the same standardized field, validation stops and asks you to resolve the duplicate rather than silently selecting one.

### Preparation checklist

1. Use one header row and one animal record per row. Keep repeated measurements as separate records with an animal ID and, ideally, a record/date identifier.
2. Use numeric values without unit text. Measurements must be in centimetres and weights in kilograms; do not mix units.
3. Use `Goat` or `Sheep` consistently. Blank species values and unsupported categories must be corrected.
4. Represent missing values as blank cells, not zero. Do not add subtotals, merged cells, title rows, or footnotes inside the data range.
5. Standardize breed, sex, location and other category labels. Remove direct personal identifiers.
6. Review all out-of-range, parsing, missingness and duplicate warnings against the source records. The platform flags rather than automatically deletes outliers.

The upload workspace performs schema normalization, validation, descriptive summaries, missingness reporting, species distributions, numeric trait distributions, and optional subgroup counts. It provides downloadable normalized data and a quality report. Uploaded data are session-scoped and do not overwrite the bundled Mali reference dataset.

**Important model limitation:** the current body-weight models were trained on the Mali reference population. Uploading a new dataset does not retrain or externally validate them. Predictions on other populations must be treated as exploratory until evaluated against observed weights using an appropriate independent validation design.
