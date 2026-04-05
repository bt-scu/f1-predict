# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

RacePredict is an F1 race outcome predictor. The backend pulls session data from the FastF1 library into a local PostgreSQL database, builds a feature matrix, trains a PyTorch MLP, and serves predictions via FastAPI. Currently in **Phase 1** (ML pipeline, local only) — see `../ROADMAP.md` for the full build plan.

## Environment Setup

Activate the local virtualenv before running anything:
```bash
source f1predictvenv/bin/activate
```

Database runs on port **5433** (non-default to avoid conflicts). Connection string: `postgresql+asyncpg://racepredict:racepredict@localhost:5433/racepredict`. Copy `.env.example` → `.env`.

## Common Commands

```bash
# Create all DB tables (run once after DB is up)
python -m data.migrate

# Extract F1 session data for years 2023–2025 into Postgres
python -m data.extract

# Train the model (produces a .pt weights file)
python -m model.train

# Run inference for the next race
python -m model.predict
```

## Architecture

All modules are run as Python packages from `backend/` (use `python -m <module>`).

**Data pipeline** (`data/`):
- `schemas.py` — SQLAlchemy async ORM models + engine setup. Tables: `events`, `drivers`, `practice_laps`, `qualifying`, `race_results`, `predictions`.
- `extract.py` — Pulls data from FastF1 API into Postgres. Each `fetch_*` function is idempotent (checks for existing rows before inserting). `run_extraction()` loops over `years = [2023, 2024, 2025]`, skipping sprint weekends. Practice laps: top 7 accurate laps per driver per session.
- `features.py` — Builds the 15-feature training matrix from DB (not yet implemented).
- `migrate.py` — One-shot table creation via `Base.metadata.create_all`.

**Model** (`model/`):
- `net.py` — PyTorch MLP definition (not yet implemented).
- `train.py` — Training loop, saves `.pt` weights (not yet implemented).
- `eval.py` — MAE on finish position, top-3 accuracy (not yet implemented).
- `predict.py` — Loads weights, returns ranked finishing order (not yet implemented).

**API** (`api/routes.py`) — FastAPI routes (`/predictions`, `/predictions/{race_id}`, `/results`). Not yet implemented.

**Jobs** (`jobs/scheduler.py`) — APScheduler cron job for Thursday pre-race predictions. Not yet implemented.

**Config** (`config.py`) — Pydantic `BaseSettings`, reads from `.env`. Only one setting: `database_url`.

## Key Patterns

- All DB access is async (`asyncpg` + SQLAlchemy async). Use `AsyncSessionLocal` for sessions, `get_db()` as a FastAPI dependency.
- Raw SQL via `text()` is used throughout `extract.py` instead of ORM queries — keep this consistent in data extraction code.
- FastF1 sessions are loaded with `laps=False, telemetry=False, weather=False, messages=False` unless laps are explicitly needed, to minimize download size.
- The `Qualifying` table stores pre-computed derived fields (`gap_to_pole_s`, `teammate_quali_delta_s`) so `features.py` doesn't have to recompute them.