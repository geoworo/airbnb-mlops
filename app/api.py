import pickle
from fastapi import FastAPI, HTTPException
import os
import pandas as pd
from pydantic import BaseModel
from contextlib import asynccontextmanager

MODEL_PATH = os.getenv('MODEL_PATH', '/app/models/model.pkl')
model = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global model
    if model is None:
        if not os.path.exists(MODEL_PATH):
            raise RuntimeError()
        with open(MODEL_PATH, 'rb') as f:
            model = pickle.load(f)
    yield

app = FastAPI(title='Airbnb Pricing Prediction', lifespan=lifespan)

class ListFeatures(BaseModel):
    latitude: float
    longitude: float
    accommodates: float
    bathrooms: float | None = None
    bedrooms: float | None = None
    beds: float | None = None
    minimum_nights: float
    neighbourhood_cleansed: str
    property_type: str
    room_type: str

class PredictRequest(BaseModel):
    features: ListFeatures

@app.post('/predict')
def predict(req: PredictRequest):
    if model is None:
        raise HTTPException(status_code=503)
    try:
        features_dict = req.features.model_dump()
        df = pd.DataFrame([features_dict])
        pred = model.predict(df)
        return {'prediction': pred.tolist()}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
