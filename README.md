# 🏎️ RacePredict

F1 race prediction system built with FastAPI, PyTorch, and React.  
Predicts race winners and full finishing order using FastF1 data.

## Stack

| Layer     | Tech                          |
|-----------|-------------------------------|
| Data      | FastF1, Pandas                |
| ML        | PyTorch (MLP), scikit-learn   |
| Backend   | FastAPI, SQLAlchemy, Postgres |
| Jobs      | APScheduler (cron)            |
| Frontend  | React (Vite)                  |
| Infra     | Docker Compose                |

## Project Structure

```
racepredict/
├── backend/
│   ├── api/          # FastAPI routes
│   ├── data/         # FastF1 extraction + feature engineering
│   ├── model/        # PyTorch model, training, inference
│   ├── jobs/         # Cron scheduler
│   ├── main.py       # App entrypoint
│   ├── config.py     # Settings
│   └── db.py         # Database setup
├── frontend/         # React dashboard (Vite)
├── docker-compose.yml
└── README.md
```

## Quick Start

```bash
# 1. Start Postgres + backend
cp backend/.env.example backend/.env
docker compose up db backend

# 2. Train the model (first time)
cd backend
pip install -r requirements.txt
python -m model.train

# 3. Start frontend
cd frontend
npm install && npm run dev
```

## How It Works

1. **Data** — FastF1 pulls qualifying times, historical race results, and event schedules
2. **Features** — Grid position, quali time, rolling avg finish, DNF rate
3. **Model** — MLP trained on 2023–2024 seasons, predicts finish position per driver
4. **Cron** — Every Thursday at 09:00 UTC, predictions for the upcoming race are generated and stored
5. **Dashboard** — React app shows predictions pre-race and actuals post-race

## Roadmap

- [ ] DB models + Alembic migrations
- [ ] Store predictions in Postgres
- [ ] React dashboard (predictions table, accuracy charts)
- [ ] More features (weather, track history, team performance)
- [ ] Deploy to cloud (fly.io / Railway / AWS)
