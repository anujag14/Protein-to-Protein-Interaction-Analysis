"""
api/main.py
-----------
FastAPI REST endpoint for the Cancer Protein XGBoost classifier.
Accepts a protein's network features and returns a cancer probability + SHAP explanation.

Run locally:
    uvicorn api.main:app --reload --port 8000

Endpoints:
    GET  /health          → liveness check
    GET  /model/info      → current model metadata
    POST /predict         → single protein prediction
    POST /predict/batch   → batch prediction (list of proteins)
"""

import json
import os
from datetime import datetime
from typing import List, Optional

import joblib
import numpy as np
import shap
import xgboost as xgb
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# ── App setup ─────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Cancer Protein Classifier API",
    description=(
        "Predicts whether a protein is cancer-associated based on its "
        "position in the human protein-protein interaction (PPI) network. "
        "Built on XGBoost + SHAP · MSc Data Science (Distinction) · Coventry University"
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Load model artifacts ──────────────────────────────────────────────────────
MODEL_DIR = os.environ.get(
    "MODEL_DIR", os.path.join(os.path.dirname(__file__), "..", "model_artifacts")
)
_model: Optional[xgb.XGBClassifier] = None
_scaler: Optional[object] = None
_meta: dict = {}
_explainer: Optional[shap.TreeExplainer] = None


def load_artifacts():
    global _model, _scaler, _meta, _explainer
    model_path = os.path.join(MODEL_DIR, "xgboost_model.json")
    scaler_path = os.path.join(MODEL_DIR, "scaler.pkl")
    meta_path = os.path.join(MODEL_DIR, "model_meta.json")

    if os.path.exists(model_path):
        _model = xgb.XGBClassifier()
        _model.load_model(model_path)
        _explainer = shap.TreeExplainer(_model)
        print(f"✅ Model loaded from {model_path}")
    else:
        print(f"⚠️  Model file not found at {model_path}. Run train_mlflow.py first.")

    if os.path.exists(scaler_path):
        _scaler = joblib.load(scaler_path)

    if os.path.exists(meta_path):
        with open(meta_path) as f:
            _meta = json.load(f)


load_artifacts()

FEATURES = [
    "degree",
    "betweenness",
    "closeness",
    "eigenvector",
    "clustering_coef",
    "cancer_neighbour_ratio",
    "protein_length",
]

# ── Request / Response schemas ────────────────────────────────────────────────


class ProteinFeatures(BaseModel):
    protein_id: Optional[str] = Field(None, example="BRCA1")
    degree: float = Field(
        ..., ge=0, example=45, description="Number of interaction partners"
    )
    betweenness: float = Field(
        ..., ge=0, example=0.012, description="Betweenness centrality (normalised)"
    )
    closeness: float = Field(
        ..., ge=0, example=0.41, description="Closeness centrality"
    )
    eigenvector: float = Field(
        ..., ge=0, example=0.08, description="Eigenvector centrality"
    )
    clustering_coef: float = Field(
        ..., ge=0, example=0.15, description="Local clustering coefficient"
    )
    cancer_neighbour_ratio: float = Field(
        ...,
        ge=0,
        le=1,
        example=0.6,
        description="Fraction of neighbours labelled cancer (training set only)",
    )
    protein_length: float = Field(
        0, ge=0, example=1863, description="Amino acid sequence length"
    )


class PredictionResponse(BaseModel):
    protein_id: Optional[str]
    cancer_probability: float
    prediction: str  # "Cancer-associated" | "Normal"
    confidence: str  # "High" | "Medium" | "Low"
    shap_contributions: dict  # feature → SHAP value
    model_version: str
    timestamp: str


class BatchRequest(BaseModel):
    proteins: List[ProteinFeatures]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_version: str
    timestamp: str


# ── Helpers ───────────────────────────────────────────────────────────────────


def _confidence(prob: float) -> str:
    if prob >= 0.75 or prob <= 0.25:
        return "High"
    if prob >= 0.60 or prob <= 0.40:
        return "Medium"
    return "Low"


def _predict_single(pf: ProteinFeatures) -> PredictionResponse:
    if _model is None:
        raise HTTPException(
            status_code=503, detail="Model not loaded. Run train_mlflow.py first."
        )

    x = np.array(
        [
            [
                pf.degree,
                pf.betweenness,
                pf.closeness,
                pf.eigenvector,
                pf.clustering_coef,
                pf.cancer_neighbour_ratio,
                pf.protein_length,
            ]
        ]
    )
    if _scaler:
        x = _scaler.transform(x)

    prob = float(_model.predict_proba(x)[0, 1])
    label = "Cancer-associated" if prob >= 0.5 else "Normal"

    # SHAP explanation
    shap_vals = {}
    if _explainer:
        sv = _explainer.shap_values(x)[0]
        shap_vals = {feat: round(float(sv[i]), 5) for i, feat in enumerate(FEATURES)}

    return PredictionResponse(
        protein_id=pf.protein_id,
        cancer_probability=round(prob, 4),
        prediction=label,
        confidence=_confidence(prob),
        shap_contributions=shap_vals,
        model_version=_meta.get("run_id", "unknown")[:8],
        timestamp=datetime.utcnow().isoformat() + "Z",
    )


# ── Endpoints ─────────────────────────────────────────────────────────────────


@app.get("/health", response_model=HealthResponse, tags=["System"])
def health():
    return HealthResponse(
        status="ok",
        model_loaded=_model is not None,
        model_version=_meta.get("run_id", "not loaded")[:8],
        timestamp=datetime.utcnow().isoformat() + "Z",
    )


@app.get("/model/info", tags=["System"])
def model_info():
    """Return model metadata: features, training metrics, MLflow run ID."""
    return {
        "features": FEATURES,
        "training_metrics": _meta.get("metrics", {}),
        "mlflow_run_id": _meta.get("run_id", "unknown"),
        "model_loaded": _model is not None,
    }


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
def predict(protein: ProteinFeatures):
    """
    Predict cancer association for a single protein.

    Example curl:
        curl -X POST http://localhost:8000/predict \\
          -H "Content-Type: application/json" \\
          -d '{"protein_id":"BRCA1","degree":45,"betweenness":0.012,
               "closeness":0.41,"eigenvector":0.08,"clustering_coef":0.15,
               "cancer_neighbour_ratio":0.6,"protein_length":1863}'
    """
    return _predict_single(protein)


@app.post("/predict/batch", tags=["Prediction"])
def predict_batch(request: BatchRequest):
    """Predict for a list of proteins in one call."""
    return [_predict_single(p) for p in request.proteins]


@app.get("/", tags=["System"])
def root():
    return {
        "name": "Cancer Protein Classifier API",
        "docs": "/docs",
        "health": "/health",
        "predict": "/predict",
    }
