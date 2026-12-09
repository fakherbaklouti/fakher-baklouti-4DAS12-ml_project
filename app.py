"""FastAPI service for customer churn prediction."""

from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from model_pipeline import load_model, predict

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.joblib"
SCALER_PATH = BASE_DIR / "scaler.joblib"


class CustomerFeatures(BaseModel):
    """Input features required for churn prediction."""

    CreditScore: int = Field(ge=0)
    Gender: int = Field(ge=0, le=1)
    Age: int = Field(gt=0)
    Tenure: int = Field(ge=0)
    Balance: float = Field(ge=0)
    NumOfProducts: int = Field(gt=0)
    HasCrCard: int = Field(ge=0, le=1)
    IsActiveMember: int = Field(ge=0, le=1)
    EstimatedSalary: float = Field(ge=0)


class RetrainRequest(BaseModel):
    """Hyperparameters for model retraining."""

    n_estimators: int = Field(default=100, ge=10, le=500)
    max_depth: int | None = Field(default=None, ge=1, le=50)
    min_samples_split: int = Field(default=2, ge=2, le=20)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model and scaler once when the API starts."""

    if not MODEL_PATH.is_file():
        raise RuntimeError(f"Model file not found: {MODEL_PATH}")

    if not SCALER_PATH.is_file():
        raise RuntimeError(f"Scaler file not found: {SCALER_PATH}")

    app.state.model = load_model(str(MODEL_PATH))
    app.state.scaler = joblib.load(SCALER_PATH)

    yield


app = FastAPI(
    title="Customer Churn Prediction API",
    description="REST API exposing the customer churn prediction model.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/")
async def root():
    """API welcome endpoint."""
    return {"message": "Customer Churn Prediction API is running"}


@app.post("/predict")
async def predict_customer(
    customer: CustomerFeatures,
):
    """Predict whether a customer will leave the bank."""

    try:
        features = np.array(
            [
                [
                    customer.CreditScore,
                    customer.Gender,
                    customer.Age,
                    customer.Tenure,
                    customer.Balance,
                    customer.NumOfProducts,
                    customer.HasCrCard,
                    customer.IsActiveMember,
                    customer.EstimatedSalary,
                ]
            ],
            dtype=float,
        )

        prediction = predict(
            features,
            model=app.state.model,
            scaler=app.state.scaler,
        )

        return {"prediction": int(prediction[0])}

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {exc}",
        ) from exc


@app.post("/retrain")
async def retrain_model(request: RetrainRequest):
    """Retrain the Random Forest model with new hyperparameters."""

    try:
        from model_pipeline import prepare_data, train_model, save_model

        x_train, x_test, y_train, y_test = prepare_data()

        new_model = train_model(
            x_train,
            y_train,
            n_estimators=request.n_estimators,
            max_depth=request.max_depth,
            min_samples_split=request.min_samples_split,
        )

        save_model(new_model, str(MODEL_PATH))

        new_scaler = joblib.load(SCALER_PATH)

        app.state.model = new_model
        app.state.scaler = new_scaler

        return {
            "message": "Model retrained successfully",
            "n_estimators": request.n_estimators,
            "max_depth": request.max_depth,
            "min_samples_split": request.min_samples_split,
        }

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Retraining failed: {exc}",
        ) from exc
