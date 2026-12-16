from contextlib import asynccontextmanager
import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

ml = {}

@asynccontextmanager
async def lifespan(app):
    ml["model"] = joblib.load("model.joblib")
    yield

app = FastAPI(lifespan=lifespan)

class Machine(BaseModel):
    air_temp_k: float
    process_temp_k: float
    rotational_speed_rpm: float
    torque_nm: float
    tool_wear_min: float

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict")
def predict(m: Machine):
    X = pd.DataFrame([m.model_dump()])
    return {
        "prediction": int(ml["model"].predict(X)[0]),
        "failure_probability": float(ml["model"].predict_proba(X)[0, 1]),
    }
