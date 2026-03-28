"""
Training loop for RacePredictNet.
Run this manually to train/retrain the model.
"""
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import pickle
import os

from model.net import RacePredictNet
from data.features import build_feature_matrix
from data.extract import get_race_results

FEATURE_COLS = ["grid_position", "quali_time_s", "avg_finish", "dnf_rate"]
MODEL_PATH = "model/weights/race_predict.pt"
SCALER_PATH = "model/weights/scaler.pkl"


def collect_training_data(years: list, skip_last_n: int = 1) -> pd.DataFrame:
    """Collect feature matrix + actual results for multiple seasons."""
    from data.extract import get_event_schedule
    all_rows = []

    for year in years:
        schedule = get_event_schedule(year)
        rounds = schedule[schedule["EventFormat"] != "testing"]["RoundNumber"].tolist()
        # skip last N rounds (they may be upcoming / no results)
        rounds = rounds[:-skip_last_n] if skip_last_n else rounds

        for rnd in rounds:
            try:
                features = build_feature_matrix(year, rnd)
                results = get_race_results(year, rnd)
                results["Position"] = pd.to_numeric(results["Position"], errors="coerce")
                merged = features.merge(
                    results[["Abbreviation", "Position"]].rename(columns={"Position": "actual_position"}),
                    on="Abbreviation",
                    how="inner",
                )
                merged["year"] = year
                merged["round"] = rnd
                all_rows.append(merged)
            except Exception as e:
                print(f"Skipping {year} round {rnd}: {e}")
                continue

    if not all_rows:
        raise ValueError("No training data collected.")
    return pd.concat(all_rows, ignore_index=True)


def train(years: list = None, epochs: int = 100, lr: float = 1e-3):
    if years is None:
        years = [2023, 2024]

    print("Collecting training data...")
    df = collect_training_data(years)
    df = df.dropna(subset=FEATURE_COLS + ["actual_position"])

    X = df[FEATURE_COLS].values.astype(np.float32)
    y = df["actual_position"].values.astype(np.float32)

    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.15, random_state=42)

    X_train = torch.tensor(X_train)
    y_train = torch.tensor(y_train)
    X_val = torch.tensor(X_val)
    y_val = torch.tensor(y_val)

    model = RacePredictNet(input_dim=len(FEATURE_COLS))
    optimizer = optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    print(f"Training on {len(X_train)} samples, validating on {len(X_val)}...")
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        preds = model(X_train)
        loss = loss_fn(preds, y_train)
        loss.backward()
        optimizer.step()

        if epoch % 10 == 0:
            model.eval()
            with torch.no_grad():
                val_preds = model(X_val)
                val_loss = loss_fn(val_preds, y_val)
            print(f"Epoch {epoch:>4} | train_loss={loss.item():.4f} | val_loss={val_loss.item():.4f}")

    os.makedirs("model/weights", exist_ok=True)
    torch.save(model.state_dict(), MODEL_PATH)
    with open(SCALER_PATH, "wb") as f:
        pickle.dump(scaler, f)

    print(f"Model saved to {MODEL_PATH}")
    print(f"Scaler saved to {SCALER_PATH}")
    return model, scaler


if __name__ == "__main__":
    train()
