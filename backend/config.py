from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    database_url: str = "postgresql+asyncpg://racepredict:racepredict@localhost:5433/racepredict"
    
    class Config:
        env_file = ".env"


settings = Settings()
