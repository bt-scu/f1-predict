"""
Feature engineering for the RacePredict model.
Builds a feature matrix from historical FastF1 data.
"""
import pandas as pd
import numpy as np
from data.extract import get_race_results, get_qualifying_results


def build_driver_history(year: int, up_to_round: int, lookback: int = 5) -> pd.DataFrame:
    """
    Build rolling driver stats from previous races.
    Returns per-driver features like avg finish position, DNF rate, etc.
    """
    records = []
    for rnd in range(max(1, up_to_round - lookback), up_to_round):
        try:
            results = get_race_results(year, rnd)
            results["Round"] = rnd
            records.append(results)
        except Exception:
            continue

    if not records:
        return pd.DataFrame()

    history = pd.concat(records, ignore_index=True)
    history["Position"] = pd.to_numeric(history["Position"], errors="coerce")
    history["DNF"] = history["Status"].apply(lambda s: 0 if str(s) in ["Finished", "+1 Lap", "+2 Laps"] else 1)

    agg = history.groupby("Abbreviation").agg(
        avg_finish=("Position", "mean"),
        dnf_rate=("DNF", "mean"),
        races_counted=("Round", "count"),
    ).reset_index()

    return agg


def build_feature_matrix(year: int, round_number: int) -> pd.DataFrame:
    """
    Combine qualifying + driver history into a single feature matrix
    for predicting race finishing order.
    """
    quali = get_qualifying_results(year, round_number)
    history = build_driver_history(year, round_number)

    # Use best quali time available (Q3 > Q2 > Q1)
    def best_time(row):
        for col in ["Q3", "Q2", "Q1"]:
            if pd.notna(row.get(col)):
                return row[col].total_seconds() if hasattr(row[col], "total_seconds") else float(row[col])
        return np.nan

    quali["quali_time_s"] = quali.apply(best_time, axis=1)
    quali["grid_position"] = quali["Position"].astype(float)

    df = quali[["Abbreviation", "TeamName", "quali_time_s", "grid_position"]].copy()

    if not history.empty:
        df = df.merge(history[["Abbreviation", "avg_finish", "dnf_rate"]], on="Abbreviation", how="left")
    else:
        df["avg_finish"] = np.nan
        df["dnf_rate"] = np.nan

    # Fill missing with median (new drivers, etc.)
    df["avg_finish"] = df["avg_finish"].fillna(df["avg_finish"].median())
    df["dnf_rate"] = df["dnf_rate"].fillna(df["dnf_rate"].median())

    return df.reset_index(drop=True)
