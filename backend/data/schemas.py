from sqlalchemy import (
    Column, Integer, String, Float, Date, DateTime,
    ForeignKey, UniqueConstraint
)
from sqlalchemy.orm import DeclarativeBase
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from sqlalchemy.orm import sessionmaker
from datetime import datetime

from config import settings


# ── Engine & session ──────────────────────────────────────────────────────────

engine = create_async_engine(settings.database_url, echo=False)
AsyncSessionLocal = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)


async def get_db():
    async with AsyncSessionLocal() as session:
        yield session


# ── Base ──────────────────────────────────────────────────────────────────────

class Base(DeclarativeBase):
    pass


# ── Tables ────────────────────────────────────────────────────────────────────

class Event(Base):
    __tablename__ = "events"

    id        = Column(Integer, primary_key=True)
    season    = Column(Integer, nullable=False)
    round     = Column(Integer, nullable=False)
    name      = Column(String,  nullable=False)
    circuit   = Column(String,  nullable=False)
    location  = Column(String,  nullable=False)
    country   = Column(String,  nullable=False)
    date      = Column(Date,    nullable=False)
    is_sprint = Column(Integer, default=0)

    __table_args__ = (UniqueConstraint("season", "round", name="uq_event_season_round"),)


class Driver(Base):
    __tablename__ = "drivers"

    id            = Column(Integer, primary_key=True)
    event_id      = Column(Integer, ForeignKey("events.id"), nullable=False)
    code          = Column(String(3), nullable=False)
    full_name     = Column(String,    nullable=False)
    team_name     = Column(String,    nullable=False)
    driver_number = Column(Integer)

    __table_args__ = (UniqueConstraint("event_id", "code", name="uq_driver_event_code"),)


class PracticeLap(Base):
    # No UniqueConstraint here — same driver can have identical lap times.
    # Duplicate prevention handled in extract.py (check before inserting).
    __tablename__ = "practice_laps"

    id           = Column(Integer, primary_key=True)
    event_id     = Column(Integer, ForeignKey("events.id"),  nullable=False)
    driver_id    = Column(Integer, ForeignKey("drivers.id"), nullable=False)
    session_type = Column(String(3), nullable=False) 
    lap_time_s   = Column(Float,     nullable=False)
    compound     = Column(String,    nullable=True)   
    created_at   = Column(DateTime,  default=datetime.utcnow)


class Qualifying(Base):
    __tablename__ = "qualifying"

    id                     = Column(Integer, primary_key=True)
    event_id               = Column(Integer, ForeignKey("events.id"),  nullable=False)
    driver_id              = Column(Integer, ForeignKey("drivers.id"), nullable=False)
    q1_s                   = Column(Float, nullable=True) 
    q2_s                   = Column(Float, nullable=True)
    q3_s                   = Column(Float, nullable=True)
    best_time_s            = Column(Float, nullable=False)
    grid_position          = Column(Integer, nullable=False)
    gap_to_pole_s          = Column(Float, nullable=False)
    teammate_quali_delta_s = Column(Float, nullable=True)

    __table_args__ = (UniqueConstraint("event_id", "driver_id", name="uq_qualifying_event_driver"),)


# ── YOUR TURN ─────────────────────────────────────────────────────────────────
# Write RaceResult and Prediction below.

class RaceResult(Base):
    __tablename__ = "race_results"

    id              = Column(Integer, primary_key=True)
    event_id        = Column(Integer, ForeignKey("events.id"),  nullable=False)
    driver_id       = Column(Integer, ForeignKey("drivers.id"), nullable=False)
    finish_position = Column(Integer, nullable=True)            # null if DNF before classification
    status          = Column(String,  nullable=False)           # "Finished", "DNF", "+1 Lap" etc.
    points          = Column(Float,   nullable=False)

    __table_args__ = (UniqueConstraint("event_id", "driver_id", name="uq_race_event_driver"),)


class Prediction(Base):
    __tablename__ = "predictions"                               # fix: was "race_results" (duplicate tablename)

    id                 = Column(Integer, primary_key=True)
    event_id           = Column(Integer, ForeignKey("events.id"),  nullable=False)
    driver_id          = Column(Integer, ForeignKey("drivers.id"), nullable=False)
    predicted_position = Column(Integer, nullable=False)        # fix: shouldn't be nullable
    confidence_score   = Column(Float,   nullable=True)         # fix: Float not FLoat, nullable not Nullable
    model_version      = Column(String,  nullable=False)        # fix: nullable not Nullable
    created_at         = Column(DateTime, default=datetime.utcnow)

    __table_args__ = (UniqueConstraint("event_id", "driver_id", "model_version", name="uq_prediction_event_driver_model"),)

