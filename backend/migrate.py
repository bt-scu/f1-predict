"""
Run this once to create all tables in Postgres.
Usage: python migrate.py
"""
import asyncio
from data.schemas import Base, engine


async def create_tables():
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    print("All tables created.")


if __name__ == "__main__":
    asyncio.run(create_tables())
