import asyncio
import fastf1
from sqlalchemy import text
from data.schemas import AsyncSessionLocal

years = [2023, 2024, 2025]


# ── Helpers ───────────────────────────────────────────────────────────────────

async def _get_event_id(year, round_number, db):
    result = await db.execute(
        text("SELECT id FROM events WHERE season=:y AND round=:r"),
        {"y": year, "r": round_number}
    )
    return result.scalar()


async def _insert_practice_laps(session, session_name, event_id, db):
    """Filter accurate laps, take top 7 per driver, insert into practice_laps."""
    # duplicate guard — skip if already loaded
    count = await db.execute(text("""
        SELECT COUNT(*) FROM practice_laps
        WHERE event_id = :event_id AND session_type = :session_type
    """), {"event_id": event_id, "session_type": session_name})
    if count.scalar() > 0:
        print(f"  {session_name} already loaded, skipping")
        return

    laps = session.laps
    accurate = laps[laps["IsAccurate"] == True]

    rows = []
    for driver_code, group in accurate.groupby("Driver"):
        top7 = group.nsmallest(7, "LapTime")

        # look up driver_id
        result = await db.execute(text("""
            SELECT id FROM drivers WHERE event_id = :event_id AND code = :code
        """), {"event_id": event_id, "code": driver_code})
        driver_id = result.scalar()
        if not driver_id:
            continue  # driver not in DB (e.g. substitute not in quali), skip

        for _, lap in top7.iterrows():
            rows.append({
                "event_id": event_id,
                "driver_id": driver_id,
                "session_type": session_name,
                "lap_time_s": lap["LapTime"].total_seconds(),
                "compound": lap.get("Compound", None),
            })

    if rows:
        await db.execute(text("""
            INSERT INTO practice_laps (event_id, driver_id, session_type, lap_time_s, compound)
            VALUES (:event_id, :driver_id, :session_type, :lap_time_s, :compound)
        """), rows)
        await db.commit()
    print(f"  {session_name} — {len(rows)} laps inserted")


# ── Fetch functions ───────────────────────────────────────────────────────────

async def fetch_event(round_number, year, db):
    event = fastf1.get_event(year, round_number)

    name      = event["EventName"]
    location  = event["Location"]
    circuit   = event["OfficialEventName"]
    country   = event["Country"]
    date      = event["EventDate"].date()
    is_sprint = 1 if event["EventFormat"] == "sprint" else 0

    await db.execute(text("""
        INSERT INTO events (season, round, name, circuit, location, country, date, is_sprint)
        VALUES (:season, :round, :name, :circuit, :location, :country, :date, :is_sprint)
        ON CONFLICT DO NOTHING
    """), {
        "season": year, "round": round_number, "name": name,
        "circuit": circuit, "location": location, "country": country,
        "date": date, "is_sprint": is_sprint,
    })
    await db.commit()
    print(f"Event: {year} R{round_number} — {name}")


async def fetch_drivers(round_number, year, db):
    event_id = await _get_event_id(year, round_number, db)

    session = fastf1.get_session(year, round_number, "Q")
    session.load(laps=False, telemetry=False, weather=False, messages=False)

    for _, driver in session.results.iterrows():
        await db.execute(text("""
            INSERT INTO drivers (event_id, code, full_name, team_name, driver_number)
            VALUES (:event_id, :code, :full_name, :team_name, :driver_number)
            ON CONFLICT DO NOTHING
        """), {
            "event_id": event_id,
            "code": driver["Abbreviation"],
            "full_name": driver["FullName"],
            "team_name": driver["TeamName"],
            "driver_number": int(driver["DriverNumber"]),
        })
    await db.commit()
    print(f"Drivers: {year} R{round_number}")


async def fetch_practice(round_number, year, db):
    event_id = await _get_event_id(year, round_number, db)

    is_sprint_result = await db.execute(
        text("SELECT is_sprint FROM events WHERE season=:y AND round=:r"),
        {"y": year, "r": round_number}
    )
    is_sprint = is_sprint_result.scalar()

    # FP1 always exists
    session1 = fastf1.get_session(year, round_number, "FP1")
    session1.load(laps=True, telemetry=False, weather=False, messages=False)
    await _insert_practice_laps(session1, "FP1", event_id, db)

    # FP2 and FP3 only on conventional weekends
    if not is_sprint:
        session2 = fastf1.get_session(year, round_number, "FP2")
        session2.load(laps=True, telemetry=False, weather=False, messages=False)
        await _insert_practice_laps(session2, "FP2", event_id, db)

        session3 = fastf1.get_session(year, round_number, "FP3")
        session3.load(laps=True, telemetry=False, weather=False, messages=False)
        await _insert_practice_laps(session3, "FP3", event_id, db)


async def fetch_quali(round_number, year, db):
    # TODO: implement
    pass


async def fetch_race(round_number, year, db):
    # TODO: implement
    pass


# ── Main extraction loop ──────────────────────────────────────────────────────

async def run_extraction():
    async with AsyncSessionLocal() as db:
        for y in years:
            schedule = fastf1.get_event_schedule(y)
            races = schedule[
                (schedule["EventFormat"] == "conventional") &
                (schedule["RoundNumber"] > 0)
            ]
            for _, event_row in races.iterrows():
                r = int(event_row["RoundNumber"])
                print(f"\n--- {y} Round {r} ---")
                await fetch_event(r, y, db)
                await fetch_drivers(r, y, db)   # must be before practice/quali/race
                await fetch_practice(r, y, db)
                await fetch_quali(r, y, db)
                await fetch_race(r, y, db)


if __name__ == "__main__":
    asyncio.run(run_extraction())
