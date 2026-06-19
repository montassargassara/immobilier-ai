"""
Monitoring endpoints — model status, prediction statistics, market intelligence.
"""
import logging
from fastapi import APIRouter, Request

from app.config import settings

logger = logging.getLogger(__name__)
router = APIRouter()


@router.get("/model-status", summary="Statut et métriques des modèles actifs")
def model_status(request: Request):
    price_svc = getattr(request.app.state, "price_service", None)
    rec_svc   = getattr(request.app.state, "rec_service",   None)

    # Model registry metadata
    registry_info = None
    try:
        from ml.model_registry import ModelRegistry
        reg = ModelRegistry(settings.models_dir)
        registry_info = reg.get_current()
    except Exception as e:
        logger.warning(f"Registry read failed: {e}")

    # Comparable engine status
    comp_info = {"enabled": False, "indexed_properties": 0}
    if price_svc and hasattr(price_svc, "_comparable") and price_svc._comparable:
        comp = price_svc._comparable
        comp_info = {
            "enabled":            comp.is_ready(),
            "indexed_properties": len(comp._df) if comp._df is not None else 0,
        }

    return {
        "status": "ready" if (price_svc and price_svc.is_ready()) else "not_ready",
        "version": settings.app_version,
        "services": {
            "price_estimation":  price_svc.is_ready()  if price_svc else False,
            "recommendations":   rec_svc.is_ready()    if rec_svc   else False,
            "comparable_engine": comp_info,
        },
        "model_registry": registry_info,
        "config": {
            "xgb_weight":            settings.xgb_weight,
            "knn_weight":            settings.knn_weight,
            "knn_neighbors":         settings.knn_neighbors,
            "knn_max_distance_km":   settings.knn_max_distance_km,
            "calibration_enabled":   settings.calibration_enabled,
            "time_adjustment_enabled": settings.time_adjustment_enabled,
        },
    }


@router.get("/prediction-stats", summary="Statistiques des estimations loggées")
def prediction_stats(request: Request):
    try:
        from app.services.prediction_logger import PredictionLogger
        pl = PredictionLogger(settings.models_dir)
        return pl.get_stats()
    except Exception as e:
        return {"error": str(e)}


@router.get("/market-indices", summary="Indices de marché par district")
def market_indices(city: str | None = None):
    from ml.market_calibration import DISTRICT_MARKET_INDEX, CITY_FALLBACK_INDEX
    if city:
        from ml.geo_data import DISTRICTS
        city_districts = DISTRICTS.get(city, {})
        result = {}
        for d_name in city_districts:
            idx = DISTRICT_MARKET_INDEX.get(d_name, CITY_FALLBACK_INDEX.get(city, 1.0))
            result[d_name] = round(idx, 3)
        return {"city": city, "indices": result}
    return {
        "districts": {k: round(v, 3) for k, v in DISTRICT_MARKET_INDEX.items()},
        "cities":    {k: round(v, 3) for k, v in CITY_FALLBACK_INDEX.items()},
    }


@router.get("/districts", summary="Liste des districts connus")
def list_districts(city: str | None = None):
    from ml.geo_data import DISTRICTS
    if city:
        dists = DISTRICTS.get(city, {})
        return {
            "city": city,
            "districts": [
                {
                    "name":        name,
                    "lat":         d["lat"],
                    "lon":         d["lon"],
                    "sale_per_m2": d["sale_per_m2"],
                    "rent_per_m2": d["rent_per_m2"],
                    "standing":    d["standing"],
                }
                for name, d in dists.items()
            ],
        }
    return {
        "cities": list(DISTRICTS.keys()),
        "total_districts": sum(len(v) for v in DISTRICTS.values()),
    }
