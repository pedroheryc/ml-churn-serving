"""FastAPI app serving the active model version.

Run with: ``uvicorn churn_serving.api:app``
"""

from __future__ import annotations

import logging
import os
import threading
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, HTTPException, Request

from churn_serving import model_store
from churn_serving.data import FEATURES, generate_customers
from churn_serving.schemas import Prediction, PredictRequest, PredictResponse, ReloadResponse

DEFAULT_THRESHOLD = 0.5

logger = logging.getLogger(__name__)
# Serializes reloads so a slow load of an old version cannot overwrite a newer one.
_reload_lock = threading.Lock()


@asynccontextmanager
async def lifespan(app: FastAPI):
    root = model_store.store_root()
    try:
        app.state.model = model_store.load_model(root, os.environ.get("CHURN_MODEL_VERSION"))
    except FileNotFoundError:
        app.state.model = None  # /health reports not-ready instead of crashing on boot
    app.state.threshold = float(os.environ.get("CHURN_THRESHOLD", DEFAULT_THRESHOLD))
    yield


app = FastAPI(title="churn-serving", version="0.1.0", lifespan=lifespan)


def _model(request: Request) -> model_store.LoadedModel:
    model = request.app.state.model
    if model is None:
        raise HTTPException(status_code=503, detail="no model loaded; run churn-train first")
    return model


def _check_can_score(model: model_store.LoadedModel) -> None:
    """Raise if the artifact unpickles but cannot score a valid customer."""
    proba = model.pipeline.predict_proba(generate_customers(n_rows=1)[FEATURES])
    if proba.shape != (1, 2):
        raise ValueError(f"expected one row of two class probabilities, got shape {proba.shape}")


@app.get("/health")
def health(request: Request) -> dict:
    model = request.app.state.model
    return {"status": "ok" if model else "no-model", "model_version": model and model.version}


@app.get("/model")
def model_info(request: Request) -> dict:
    return _model(request).metadata


@app.post("/admin/reload", response_model=ReloadResponse)
def reload_model(request: Request) -> ReloadResponse:
    """Load the store's active version and swap it in; on failure keep the current model.

    The new model is loaded and scores a sample row before the single assignment that
    publishes it, and each request reads ``app.state.model`` once, so no request sees a
    partial swap.
    """
    pinned = os.environ.get("CHURN_MODEL_VERSION")
    if pinned:
        raise HTTPException(
            status_code=409,
            detail=f"serving is pinned to {pinned} by CHURN_MODEL_VERSION; unset it and restart",
        )
    state = request.app.state
    with _reload_lock:
        previous = state.model and state.model.version
        try:
            model = model_store.load_model(model_store.store_root())
            _check_can_score(model)
        except Exception as exc:  # a corrupt artifact can raise almost anything on unpickling
            logger.exception("model reload failed; still serving %s", previous)
            raise HTTPException(
                status_code=500,
                detail=f"reload failed ({type(exc).__name__}); still serving {previous}",
            ) from exc
        state.model = model
    logger.info("model reloaded: %s -> %s", previous, model.version)
    return ReloadResponse(model_version=model.version, previous_version=previous)


@app.post("/predict", response_model=PredictResponse)
def predict(body: PredictRequest, request: Request) -> PredictResponse:
    model = _model(request)
    threshold = request.app.state.threshold
    frame = pd.DataFrame([c.model_dump() for c in body.customers], columns=FEATURES)
    proba = model.pipeline.predict_proba(frame)[:, 1]
    return PredictResponse(
        model_version=model.version,
        threshold=threshold,
        predictions=[
            Prediction(churn_probability=round(float(p), 6), churn=bool(p >= threshold))
            for p in proba
        ],
    )
