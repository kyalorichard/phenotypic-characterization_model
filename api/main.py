"""FastAPI service for Mali small-ruminant body-weight estimation."""
from __future__ import annotations

import math
import os
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .model_service import ModelService

APP_VERSION = "1.0.1"
app = FastAPI(
    title="Mali Small Ruminant Body-Weight Estimation API",
    version=APP_VERSION,
    description="Species-specific body-weight prediction using published equations and trained ML pipelines.",
)
service = ModelService()


class PredictionRequest(BaseModel):
    heart_girth_cm: float = Field(gt=0, le=200)
    rump_height_cm: float | None = Field(default=None, gt=0, le=160)
    withers_height_cm: float | None = Field(default=None, gt=0, le=160)


class PredictionResult(BaseModel):
    species: Literal["goat", "sheep"]
    model_variant: Literal["heart_girth", "multi_morphometric"]
    estimated_weight_kg: float
    model_name: str
    model_source: str


@app.get("/")
def root():
    return {"service": "mali-body-weight-api", "version": APP_VERSION, "docs": "/docs"}


@app.get("/health")
def health():
    return {
        "status": "ok",
        "service": "mali-body-weight-api",
        "version": APP_VERSION,
        "model_repository_configured": bool(os.getenv("HF_MODEL_REPO_ID")),
        "model_loading": service.status(),
    }


@app.get("/models")
def models():
    return {
        "available": [
            {"species": "goat", "variant": "heart_girth"},
            {"species": "goat", "variant": "multi_morphometric"},
            {"species": "sheep", "variant": "heart_girth"},
            {"species": "sheep", "variant": "multi_morphometric"},
        ],
        "repository": os.getenv("HF_MODEL_REPO_ID", "not-configured"),
    }


# Register the fixed compare route before the dynamic /{variant} route.
# Otherwise, "compare" is interpreted as a variant and rejected with HTTP 422.
@app.post("/predict/{species}/compare")
def compare(species: Literal["goat", "sheep"], payload: PredictionRequest):
    results = []
    for variant in ("heart_girth", "multi_morphometric"):
        if variant == "multi_morphometric" and (
            payload.rump_height_cm is None or payload.withers_height_cm is None
        ):
            continue
        try:
            results.append(
                service.predict(
                    species=species,
                    variant=variant,
                    heart_girth_cm=payload.heart_girth_cm,
                    rump_height_cm=payload.rump_height_cm,
                    withers_height_cm=payload.withers_height_cm,
                )
            )
        except Exception as exc:
            results.append(
                {"model_variant": variant, "error": f"{type(exc).__name__}: {exc}"}
            )

    hg = payload.heart_girth_cm
    published = (
        1.8881 * math.exp(0.037002 * hg)
        if species == "goat"
        else 2.2911 * math.exp(0.033389 * hg)
    )
    return {
        "species": species,
        "published_equation_kg": published,
        "models": results,
    }


@app.post("/predict/{species}/{variant}", response_model=PredictionResult)
def predict(
    species: Literal["goat", "sheep"],
    variant: Literal["heart_girth", "multi_morphometric"],
    payload: PredictionRequest,
):
    if variant == "multi_morphometric" and (
        payload.rump_height_cm is None or payload.withers_height_cm is None
    ):
        raise HTTPException(
            status_code=422,
            detail="Rump height and withers height are required for the multi-morphometric model.",
        )
    try:
        return service.predict(
            species=species,
            variant=variant,
            heart_girth_cm=payload.heart_girth_cm,
            rump_height_cm=payload.rump_height_cm,
            withers_height_cm=payload.withers_height_cm,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Model prediction failed: {type(exc).__name__}: {exc}",
        ) from exc
