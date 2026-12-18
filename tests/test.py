import pickle
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import api as app_module
import app as train_module


@pytest.fixture
def sample_df():

    return pd.DataFrame({
        "latitude": [55.75, 55.76, np.nan, 55.80, 55.82, 55.84, 55.85, 55.86],
        "longitude": [37.61, 37.62, 37.63, 37.64, np.nan, 37.66, 37.67, 37.68],
        "accommodates": [2, 4, 3, 6, 2, 3, 5, 2],
        "bathrooms": [1.0, np.nan, 1.5, 2.0, 1.0, 1.0, 2.0, 1.0],
        "bedrooms": [1, 2, 1, 3, 1, 1, 2, 1],
        "beds": [1, 3, 2, 4, 1, 2, 3, 1],
        "minimum_nights": [2, 3, 1, 5, 2, 2, 3, 1],
        "neighbourhood_cleansed": ["A", "B", "A", "C", "B", "A", "C", "B"],
        "property_type": ["Flat", "House", "Flat", "House", "Flat", "Flat", "House", "Flat"],
        "room_type": ["Entire home/apt", "Private room", "Entire home/apt",
                      "Entire home/apt", "Private room", "Entire home/apt",
                      "Entire home/apt", "Private room"],
        "price": [5000, 8000, 6000, 12000, 4500, 7000, 11000, 5200],
    })


@pytest.fixture
def pipeline(sample_df):

    X = sample_df.drop(columns=["price"])
    y = sample_df["price"]

    pipe = train_module.build_pipeline()
    pipe.fit(X, y)
    return pipe


def test_read_data(sample_df, tmp_path):

    csv_path = tmp_path / "train.csv"
    sample_df.to_csv(csv_path, index=False)

    with patch.object(train_module, "read_s3_csv", side_effect=OSError):
        df = train_module.read_data("bucket", "key", local_path=csv_path)

    assert len(df) == len(sample_df)


def test_pipeline(pipeline, sample_df):

    X = sample_df.drop(columns=["price"])

    transformed = pipeline.named_steps["prepare"].transform(X)
    assert transformed.shape[0] == len(X)

    preds = pipeline.predict(X)
    assert len(preds) == len(X)


def test_pipeline_load(pipeline, sample_df, tmp_path):

    X = sample_df.drop(columns=["price"])
    preds = pipeline.predict(X)

    model_file = tmp_path / "model.pkl"
    with open(model_file, "wb") as f:
        pickle.dump(pipeline, f)

    with open(model_file, "rb") as f:
        loaded = pickle.load(f)

    np.testing.assert_allclose(preds, loaded.predict(X))


def test_predict(monkeypatch, pipeline):

    monkeypatch.setattr(app_module, "model", pipeline)
    client = TestClient(app_module.app)

    obj = {
        "features": {
            "latitude": 55.75,
            "longitude": 37.61,
            "accommodates": 2,
            "bathrooms": 1.0,
            "bedrooms": 1,
            "beds": 1,
            "minimum_nights": 2,
            "neighbourhood_cleansed": "A",
            "property_type": "Flat",
            "room_type": "Entire home/apt",
        }
    }
    response = client.post("/predict", json=obj)

    assert response.status_code == 200
    assert len(response.json()['prediction']) == 1
