from fastapi import APIRouter

router = APIRouter()


@router.get("/predictions")
async def get_predictions():
    """Return latest race predictions."""
    # TODO: query DB for predictions
    return {"predictions": []}


@router.get("/predictions/{race_id}")
async def get_race_prediction(race_id: int):
    """Return predictions for a specific race."""
    # TODO: query DB
    return {"race_id": race_id, "predictions": []}


@router.get("/results")
async def get_results():
    """Return actual race results vs predictions."""
    # TODO: query DB
    return {"results": []}
