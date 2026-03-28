"""
Inference: load trained model and predict finishing order for a race.
"""
import torch
import numpy as np
import pickle
from model.net import RacePredictNet
from model.train import FEATURE_COLS, MODEL_PATH, SCALER_PATH
from data.features import build_feature_matrix

_model = None
_scaler = None


def _load():
    global _model, _scaler
    if _model is None:
        with open(SCALER_PATH, "rb") as f:
            _scaler = pickle.load(f)
        m = RacePredictNet(input_dim=len(FEATURE_COLS))
        m.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
        m.eval()
        _model = m


def predict_race(year: int, round_number: int) -> list[dict]:
    """
    Returns predicted finishing order for a race as a sorted list of dicts.
    [{ "driver": "VER", "team": "Red Bull Racing", "predicted_position": 1, "score": 2.1 }, ...]
    """
    _load()
    features = build_feature_matrix(year, round_number)
    X = features[FEATURE_COLS].values.astype(np.float32)
    X_scaled = _scaler.transform(X)
    X_tensor = torch.tensor(X_scaled)

    with torch.no_grad():
        scores = _model(X_tensor).numpy()

    features["score"] = scores
    features = features.sort_values("score").reset_index(drop=True)
    features["predicted_position"] = range(1, len(features) + 1)

    return [
        {
            "driver": row["Abbreviation"],
            "team": row["TeamName"],
            "predicted_position": int(row["predicted_position"]),
            "score": float(row["score"]),
        }
        for _, row in features.iterrows()
    ]
