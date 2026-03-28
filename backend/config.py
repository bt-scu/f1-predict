from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    database_url: str = "postgresql+asyncpg://racepredict:racepredict@localhost:5433/racepredict"
    fastf1_cache_dir: str = "./cache/fastf1"
    environment: str = "development"

    class Config:
        env_file = ".env"


settings = Settings()
