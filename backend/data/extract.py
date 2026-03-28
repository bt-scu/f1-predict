"""
FastF1 data extraction utilities.
Pulls race results, qualifying, and telemetry for feature engineering.
"""
import os
import fastf1
import pandas as pd
from config import settings

# Enable FastF1 cache
os.makedirs(settings.fastf1_cache_dir, exist_ok=True)
fastf1.Cache.enable_cache(settings.fastf1_cache_dir)


def get_race_results(year: int, round_number: int) -> pd.DataFrame:
    """Load race session results for a given year/round."""
    session = fastf1.get_session(year, round_number, "R")
    session.load(telemetry=False, weather=True, messages=False)
    results = session.results[["DriverNumber", "Abbreviation", "FullName", "TeamName", "Position", "Points", "Time", "Status"]]
    return results


def get_qualifying_results(year: int, round_number: int) -> pd.DataFrame:
    """Load qualifying session results."""
    session = fastf1.get_session(year, round_number, "Q")
    session.load(telemetry=False, weather=False, messages=False)
    results = session.results[["DriverNumber", "Abbreviation", "FullName", "TeamName", "Q1", "Q2", "Q3", "Position"]]
    return results


def get_event_schedule(year: int) -> pd.DataFrame:
    """Get full season schedule."""
    schedule = fastf1.get_event_schedule(year)
    return schedule


def get_next_race(year: int) -> dict:
    """Return the next upcoming race event."""
    import datetime
    schedule = get_event_schedule(year)
    today = datetime.date.today()
    upcoming = schedule[schedule["EventDate"].dt.date >= today]
    if upcoming.empty:
        return {}
    next_event = upcoming.iloc[0]
    return {
        "round": int(next_event["RoundNumber"]),
        "name": next_event["EventName"],
        "date": str(next_event["EventDate"].date()),
        "location": next_event["Location"],
        "country": next_event["Country"],
    }
