"""
APScheduler cron jobs.
Runs predictions Thursday before each race weekend.
"""
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.cron import CronTrigger
import datetime
import logging

logger = logging.getLogger(__name__)
scheduler = AsyncIOScheduler()


async def run_weekly_prediction():
    """
    Runs every Thursday at 09:00 UTC.
    Fetches the next race, runs predictions, stores to DB.
    """
    from data.extract import get_next_race
    from model.predict import predict_race

    year = datetime.date.today().year
    next_race = get_next_race(year)

    if not next_race:
        logger.info("No upcoming race found, skipping prediction job.")
        return

    logger.info(f"Running prediction for: {next_race['name']} (Round {next_race['round']})")

    try:
        predictions = predict_race(year, next_race["round"])
        logger.info(f"Predictions generated: {len(predictions)} drivers")
        # TODO: persist predictions to DB
    except Exception as e:
        logger.error(f"Prediction job failed: {e}")


def start_scheduler():
    scheduler.add_job(
        run_weekly_prediction,
        CronTrigger(day_of_week="thu", hour=9, minute=0),
        id="weekly_prediction",
        replace_existing=True,
    )
    scheduler.start()
    logger.info("Scheduler started.")
