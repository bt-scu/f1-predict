from sqlalchemy import (
    Column, Integer, String, Float, Date, DateTime,
    ForeignKey, UniqueConstraint
)
from sqlalchemy.orm import DeclarativeBase, relationship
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
    """One row per race weekend (non-sprint only)."""
    __tablename__ = "events"

    id        = Column(Integer, primary_key=True)
    season    = Column(Integer, nullable=False)   # e.g. 2024
    round     = Column(Integer, nullable=False)   # 1–24
    name      = Column(String,  nullable=False)   # "Bahrain Grand Prix"
    circuit   = Column(String,  nullable=False)   # "Bahrain International Circuit"
    location  = Column(String,  nullable=False)   # "Sakhir"
    country   = Column(String,  nullable=False)
    date      = Column(Date,    nullable=False)   # race day
    is_sprint = Column(Integer, default=0)        # 0 = normal, 1 = sprint weekend (skipped)

    __table_args__ = (UniqueConstraint("season", "round", name="uq_event_season_round"),)

    drivers       = relationship("Driver",      back_populates="event")
    practice_laps = relationship("PracticeLap", back_populates="event")
    qualifying    = relationship("Qualifying",  back_populates="event")
    race_results  = relationship("RaceResult",  back_populates="event")
    predictions   = relationship("Prediction",  back_populates="event")


class Driver(Base):
    """Driver reference per event — stored per event because teams/numbers change season to season."""
    __tablename__ = "drivers"

    id            = Column(Integer, primary_key=True)
    event_id      = Column(Integer, ForeignKey("events.id"), nullable=False)
    code          = Column(String(3), nullable=False)  # "VER", "HAM"
    full_name     = Column(String,    nullable=False)
    team_name     = Column(String,    nullable=False)
    driver_number = Column(Integer)

    __table_args__ = (UniqueConstraint("event_id", "code", name="uq_driver_event_code"),)

    event       = relationship("Event",      back_populates="drivers")
    practice_laps = relationship("PracticeLap", back_populates="driver")
    qualifying  = relationship("Qualifying", back_populates="driver", uselist=False)
    race_result = relationship("RaceResult", back_populates="driver", uselist=False)
    predictions = relationship("Prediction", back_populates="driver")


class PracticeLap(Base):
    """Individual filtered laps from FP1/FP2/FP3 (IsAccurate=True only)."""
    __tablename__ = "practice_laps"

    id           = Column(Integer, primary_key=True)
    event_id     = Column(Integer, ForeignKey("events.id"),  nullable=False)
    driver_id    = Column(Integer, ForeignKey("drivers.id"), nullable=False)
    session_type = Column(String(3), nullable=False)   # "FP1", "FP2", "FP3"
    lap_time_s   = Column(Float,     nullable=False)   # lap time in seconds
    compound     = Column(String,    nullable=True)    # "SOFT", "MEDIUM", "HARD" — nullable, sometimes unknown
    created_at   = Column(DateTime,  default=datetime.utcnow)

    event  = relationship("Event",  back_populates="practice_laps")
    driver = relationship("Driver", back_populates="practice_laps")


class Qualifying(Base):
    """One row per driver per event — qualifying times and derived features."""
    __tablename__ = "qualifying"

    id                     = Column(Integer, primary_key=True)
    event_id               = Column(Integer, ForeignKey("events.id"),  nullable=False)
    driver_id              = Column(Integer, ForeignKey("drivers.id"), nullable=False)
    q1_s                   = Column(Float, nullable=True)   # nullable — not everyone makes Q2/Q3
    q2_s                   = Column(Float, nullable=True)
    q3_s                   = Column(Float, nullable=True)
    best_time_s            = Column(Float, nullable=False)  # best of Q1/Q2/Q3
    grid_position          = Column(Integer, nullable=False)
    gap_to_pole_s          = Column(Float, nullable=False)  # delta to P1 in seconds
    teammate_quali_delta_s = Column(Float, nullable=True)   # positive = slower than teammate

    __table_args__ = (UniqueConstraint("event_id", "driver_id", name="uq_qualifying_event_driver"),)

    event  = relationship("Event",  back_populates="qualifying")
    driver = relationship("Driver", back_populates="qualifying")


class RaceResult(Base):
    """Actual race finishing data — used as training labels."""
    __tablename__ = "race_results"

    id              = Column(Integer, primary_key=True)
    event_id        = Column(Integer, ForeignKey("events.id"),  nullable=False)
    driver_id       = Column(Integer, ForeignKey("drivers.id"), nullable=False)
    finish_position = Column(Integer, nullable=True)   # null if DNF before classified
    status          = Column(String,  nullable=False)  # "Finished", "DNF", "+1 Lap" etc.
    points          = Column(Float,   nullable=False)

    __table_args__ = (UniqueConstraint("event_id", "driver_id", name="uq_result_event_driver"),)

    event  = relationship("Event",  back_populates="race_results")
    driver = relationship("Driver", back_populates="race_result")


class Prediction(Base):
    """Model output — stored pre-race, compared to RaceResult post-race."""
    __tablename__ = "predictions"

    id                 = Column(Integer, primary_key=True)
    event_id           = Column(Integer, ForeignKey("events.id"),  nullable=False)
    driver_id          = Column(Integer, ForeignKey("drivers.id"), nullable=False)
    predicted_position = Column(Integer, nullable=False)
    confidence_score   = Column(Float,   nullable=True)   # raw model output score
    model_version      = Column(String,  nullable=False)  # e.g. "v1.0"
    created_at         = Column(DateTime, default=datetime.utcnow)

    __table_args__ = (UniqueConstraint("event_id", "driver_id", "model_version", name="uq_prediction_event_driver_model"),)

    event  = relationship("Event",  back_populates="predictions")
    driver = relationship("Driver", back_populates="predictions")
