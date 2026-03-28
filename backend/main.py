from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from api.routes import router
from jobs.scheduler import start_scheduler

app = FastAPI(title="RacePredict API", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router, prefix="/api")


@app.on_event("startup")
async def startup():
    start_scheduler()


@app.get("/health")
def health():
    return {"status": "ok"}
