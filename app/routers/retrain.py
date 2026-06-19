"""
POST /api/ai/retrain  — trigger full model retrain + comparables reload.
Can be called by the Spring Boot backend automatically after a threshold of
new properties has been added (configured via settings.retrain_threshold).
"""
import logging
from fastapi import APIRouter, Request, HTTPException, BackgroundTasks

logger = logging.getLogger(__name__)
router = APIRouter()


def _run_retrain(app):
    try:
        from ml.train_price_model import train
        from app.config import settings
        logger.info("Retrain started …")
        results = train(save_dir=settings.models_dir)

        price_svc = getattr(app.state, "price_service", None)
        if price_svc:
            price_svc.initialize()

        rec_svc = getattr(app.state, "rec_service", None)
        if rec_svc:
            rec_svc.reload_properties()

        logger.info(f"Retrain complete: {results}")
        return results
    except Exception as e:
        logger.error(f"Retrain failed: {e}", exc_info=True)
        raise


@router.post("/retrain", summary="Déclencher le réentraînement complet des modèles")
def trigger_retrain(background_tasks: BackgroundTasks, request: Request):
    """
    Launches model retrain in the background so the HTTP call returns immediately.
    The service stays available during training (old models remain loaded until
    the new ones are swapped in by `price_service.initialize()`).
    """
    price_svc = getattr(request.app.state, "price_service", None)
    if price_svc is None:
        raise HTTPException(status_code=503, detail="Price service not initialised")

    background_tasks.add_task(_run_retrain, request.app)
    return {
        "status": "retrain_started",
        "message": "Réentraînement lancé en arrière-plan. Les nouveaux modèles seront actifs dans 1–3 minutes.",
    }


@router.post("/reload-comparables", summary="Recharger le moteur de biens comparables")
def reload_comparables(request: Request):
    """Lightweight reload — only refreshes the KNN index from the database."""
    price_svc = getattr(request.app.state, "price_service", None)
    if price_svc:
        price_svc.reload_comparables()
    rec_svc = getattr(request.app.state, "rec_service", None)
    if rec_svc:
        rec_svc.reload_properties()
    return {"status": "reloaded"}
