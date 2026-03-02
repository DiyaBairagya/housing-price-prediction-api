import joblib
import numpy as np
from typing import List

model = joblib.load("model.joblib")
scaler = joblib.load("scaler.joblib")

print("Model and Scaler Loaded Successfully")


def make_prediction(data: dict) -> float:
    features = np.array([[
        data['longitude'],
        data['latitude'],
        data['housing_median_age'],
        data['total_rooms'],
        data['total_bedrooms'],
        data['population'],
        data['households'],
        data['median_income']
    ]])

    # Scale input
    features = scaler.transform(features)

    prediction = model.predict(features)
    return float(prediction[0])


def make_batch_predictions(data: List[dict]) -> List[float]:
    X = np.array([
        [
            x['longitude'],
            x['latitude'],
            x['housing_median_age'],
            x['total_rooms'],
            x['total_bedrooms'],
            x['population'],
            x['households'],
            x['median_income']
        ]
        for x in data
    ])

    # Scale batch input
    X = scaler.transform(X)

    predictions = model.predict(X)
    return predictions.tolist()