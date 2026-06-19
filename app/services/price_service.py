"""
Production-grade hybrid price estimation service.

Pipeline:
  1. Feature engineering  (GPS, district, standing, distances, amenities)
  2. XGBoost prediction   (trained on 2000+ synthetic + real properties)
  3. Comparable retrieval (structured filter → IQR clean → weighted median)
  4. Dynamic blending     (weights depend on comparable count and density)
  5. Market calibration   (district prestige index × time appreciation factor)
  6. Prediction logging   (JSONL audit trail)

Backward-compatible: all existing API fields are preserved.
"""
import logging
from typing import Optional

import joblib

from app.config import settings
from app.schemas.price import PriceRequest, PriceResponse, RentalPriceResponse
from ml.geo_data import STANDING_RANK, HIGH_DEMAND_CITIES, LOW_DEMAND_CITIES, resolve_geo
from ml.market_calibration import calibrate
from ml.geo_intelligence import distance_to_sea, distance_to_center

logger = logging.getLogger(__name__)

FEATURE_COLS = [
    "city_enc", "district_enc", "type_enc",
    "latitude", "longitude",
    "surface", "bedrooms", "bathrooms",
    "etage", "parkingSpaces", "age_building",
    "standing_enc",
    "garage", "piscine", "jardin", "meuble",
    "securite", "climatisation", "ascenseur", "terrasse", "residenceGardee",
    "vueMer", "prochePlage", "procheTransport",
    "distanceCentreVille", "distancePlage", "distanceTransport",
]

# ── Dynamic weight schedule (based on number of comparables found) ────────────
# More comparables → trust the market more; fewer → trust the model more.
_WEIGHT_TABLE = [
    (10, 0.50, 0.50),   # ≥10 comps: equal trust
    (5,  0.55, 0.45),   # ≥5  comps
    (3,  0.62, 0.38),   # ≥3  comps
    (1,  0.72, 0.28),   # ≥1  comp
    (0,  1.00, 0.00),   # 0   comps: XGBoost only
]


def _resolve_weights(n_comp: int) -> tuple[float, float]:
    for threshold, w_xgb, w_knn in _WEIGHT_TABLE:
        if n_comp >= threshold:
            return w_xgb, w_knn
    return 1.0, 0.0


class PriceService:
    def __init__(self):
        self._sale_model   = None
        self._rental_model = None
        self._le_city      = None
        self._le_district  = None
        self._le_type      = None
        self._comparable   = None
        self._logger       = None
        self._registry_ver = "unknown"
        self._ready        = False

    def initialize(self) -> None:
        models_dir  = settings.models_dir
        sale_path   = models_dir / "price_model_sale.pkl"
        rental_path = models_dir / "price_model_rental.pkl"

        if not sale_path.exists() or not rental_path.exists():
            logger.info("Price models not found — training now …")
            try:
                from ml.train_price_model import train
                train(save_dir=models_dir)
            except Exception as e:
                logger.error(f"Training failed: {e}", exc_info=True)
                return

        try:
            self._sale_model   = joblib.load(models_dir / "price_model_sale.pkl")
            self._rental_model = joblib.load(models_dir / "price_model_rental.pkl")
            self._le_city      = joblib.load(models_dir / "city_encoder.pkl")
            self._le_district  = joblib.load(models_dir / "district_encoder.pkl")
            self._le_type      = joblib.load(models_dir / "type_encoder.pkl")
            self._ready        = True
            logger.info("XGBoost price models loaded")
        except Exception as e:
            logger.error(f"Failed to load price models: {e}", exc_info=True)
            return

        try:
            from ml.model_registry import ModelRegistry
            self._registry_ver = ModelRegistry(models_dir).current_version()
        except Exception:
            pass

        try:
            from ml.comparable_engine import ComparableEngine
            self._comparable = ComparableEngine()
            self._comparable.initialize()
        except Exception as e:
            logger.warning(f"ComparableEngine unavailable: {e}")

        try:
            from app.services.prediction_logger import PredictionLogger
            self._logger = PredictionLogger(models_dir)
        except Exception as e:
            logger.warning(f"PredictionLogger unavailable: {e}")

    def is_ready(self) -> bool:
        return self._ready

    def reload_comparables(self) -> None:
        if self._comparable:
            self._comparable.reload()

    # ── Public prediction API ─────────────────────────────────────────────────

    def predict_sale(self, req: PriceRequest) -> PriceResponse:
        self._require_ready()
        geo      = self._resolve_geo(req)
        features = self._build_features(req, geo)

        # Step 1: XGBoost
        xgb_price = float(self._sale_model.predict([features])[0])
        xgb_price = max(15_000, round(xgb_price / 500) * 500)

        # Step 2: Comparable engine (uses xgb_price as reference bound)
        knn_price, n_comp = None, 0
        if self._comparable and self._comparable.is_ready():
            raw, n_comp = self._comparable.estimate(req, is_rental=False, reference_price=xgb_price)
            if raw:
                knn_price = max(15_000, round(raw / 500) * 500)

        # Step 3: Dynamic blending
        w_xgb, w_knn = _resolve_weights(n_comp)
        blended = self._blend(xgb_price, knn_price, w_xgb, w_knn)

        # Step 4: Market calibration
        final, market_idx, time_factor = blended, 1.0, 1.0
        if settings.calibration_enabled:
            listing_year = req.listingYear if settings.time_adjustment_enabled else None
            final, market_idx, time_factor = calibrate(
                blended, req.district, req.city.strip(), listing_year
            )
        final = max(15_000, round(final / 500) * 500)

        # Step 5: Confidence + margins
        conf   = self._confidence(xgb_price, knn_price, n_comp, market_idx)
        margin = self._margin(conf)

        # Step 6: Geo enrichment for response
        lat = geo["lat"]
        lon = geo["lon"]
        d_sea    = round(distance_to_sea(lat, lon), 1)
        d_center = round(distance_to_center(lat, lon, req.city.strip()), 1)

        resp = PriceResponse(
            estimatedPrice=int(final),
            confidence=conf,
            minPrice=int(round(final * (1 - margin) / 500) * 500),
            maxPrice=int(round(final * (1 + margin) / 500) * 500),
            marketDemand=self._demand(req.city),
            pricePerM2=int(final / max(req.surface, 1)),
            modelVersion=f"xgb-hybrid-{self._registry_ver}",
            xgbPrice=int(xgb_price),
            knnPrice=int(knn_price) if knn_price else None,
            blendedPrice=int(blended),
            comparablesUsed=n_comp,
            marketIndex=round(market_idx, 4),
            calibrationApplied=settings.calibration_enabled,
            timeAdjustmentFactor=round(time_factor, 4),
            xgbWeight=round(w_xgb, 3),
            knnWeight=round(w_knn, 3),
            district=req.district or geo.get("district_name"),
            distToSeaKm=d_sea,
            distToCenterKm=d_center,
        )

        self._log(req, resp, is_rental=False, w_xgb=w_xgb, w_knn=w_knn)
        return resp

    def predict_rental(self, req: PriceRequest) -> RentalPriceResponse:
        self._require_ready()
        geo      = self._resolve_geo(req)
        features = self._build_features(req, geo)

        xgb_rent = float(self._rental_model.predict([features])[0])
        xgb_rent = max(150, round(xgb_rent / 50) * 50)

        knn_rent, n_comp = None, 0
        if self._comparable and self._comparable.is_ready():
            raw, n_comp = self._comparable.estimate(req, is_rental=True, reference_price=xgb_rent)
            if raw:
                knn_rent = max(150, round(raw / 50) * 50)

        w_xgb, w_knn = _resolve_weights(n_comp)
        blended = self._blend(xgb_rent, knn_rent, w_xgb, w_knn)

        final, market_idx, time_factor = blended, 1.0, 1.0
        if settings.calibration_enabled:
            listing_year = req.listingYear if settings.time_adjustment_enabled else None
            final, market_idx, time_factor = calibrate(
                blended, req.district, req.city.strip(), listing_year
            )
        final = max(150, round(final / 50) * 50)

        conf   = self._confidence(xgb_rent, knn_rent, n_comp, market_idx)
        margin = self._margin(conf)

        lat = geo["lat"]
        lon = geo["lon"]
        d_sea    = round(distance_to_sea(lat, lon), 1)
        d_center = round(distance_to_center(lat, lon, req.city.strip()), 1)

        resp = RentalPriceResponse(
            estimatedMonthlyRent=int(final),
            confidence=conf,
            minRent=int(round(final * (1 - margin) / 50) * 50),
            maxRent=int(round(final * (1 + margin) / 50) * 50),
            marketDemand=self._demand(req.city),
            pricePerM2=int(final / max(req.surface, 1)),
            modelVersion=f"xgb-hybrid-{self._registry_ver}",
            xgbRent=int(xgb_rent),
            knnRent=int(knn_rent) if knn_rent else None,
            blendedRent=int(blended),
            comparablesUsed=n_comp,
            marketIndex=round(market_idx, 4),
            calibrationApplied=settings.calibration_enabled,
            timeAdjustmentFactor=round(time_factor, 4),
            xgbWeight=round(w_xgb, 3),
            knnWeight=round(w_knn, 3),
            district=req.district or geo.get("district_name"),
            distToSeaKm=d_sea,
            distToCenterKm=d_center,
        )

        self._log(req, resp, is_rental=True, w_xgb=w_xgb, w_knn=w_knn)
        return resp

    # ── Feature engineering ───────────────────────────────────────────────────

    def _resolve_geo(self, req: PriceRequest) -> dict:
        geo = resolve_geo(req.city.strip(), req.district)
        return {
            "lat":          req.latitude  if req.latitude  is not None else geo["lat"],
            "lon":          req.longitude if req.longitude is not None else geo["lon"],
            "standing_enc": STANDING_RANK.get(req.standing or geo.get("standing", "MOYEN"), 1),
            "district_name": req.district or req.city,
        }

    def _build_features(self, req: PriceRequest, geo: dict) -> list:
        city_enc     = self._safe_encode(self._le_city,     req.city.strip(),                   "Tunis")
        district_enc = self._safe_encode(self._le_district, (req.district or req.city).strip(), req.city.strip())
        type_enc     = self._safe_encode(self._le_type,     req.type.strip().upper(),            "APPARTEMENT")

        year = req.anneeConstruction or 2005
        age  = max(0, 2024 - year)

        proche_plage     = req.prochePlage     or (req.distancePlage     is not None and req.distancePlage     < 2.0)
        proche_transport = req.procheTransport or (req.distanceTransport is not None and req.distanceTransport < 0.5)
        dist_cv    = req.distanceCentreVille  if req.distanceCentreVille  is not None else 5.0
        dist_plage = req.distancePlage        if req.distancePlage        is not None else (0.5 if proche_plage else 20.0)
        dist_trans = req.distanceTransport    if req.distanceTransport    is not None else (0.3 if proche_transport else 2.0)

        return [
            float(city_enc), float(district_enc), float(type_enc),
            float(geo["lat"]), float(geo["lon"]),
            float(req.surface), float(req.bedrooms), float(req.bathrooms),
            float(req.etage), float(req.parkingSpaces), float(age),
            float(geo["standing_enc"]),
            int(req.garage), int(req.piscine), int(req.jardin), int(req.meuble),
            int(req.securite), int(req.climatisation), int(req.ascenseur),
            int(req.terrasse), int(req.residenceGardee),
            int(req.vueMer), int(proche_plage), int(proche_transport),
            float(dist_cv), float(dist_plage), float(dist_trans),
        ]

    # ── Blending and confidence ───────────────────────────────────────────────

    @staticmethod
    def _blend(xgb: float, knn: Optional[float], w_xgb: float, w_knn: float) -> float:
        if knn is None or w_knn == 0:
            return xgb
        return xgb * w_xgb + knn * w_knn

    @staticmethod
    def _confidence(xgb: float, knn: Optional[float], n_comp: int, market_idx: float) -> int:
        base = 70
        # Bonus for comparable agreement
        if knn is not None and n_comp >= 3:
            ratio = abs(xgb - knn) / max(xgb, 1)
            agreement = max(0, 14 - int(ratio * 75))
            base += agreement + min(n_comp, 10)
        # Bonus for well-calibrated district (close to 1.0)
        calibration_stability = max(0, 5 - int(abs(market_idx - 1.0) * 20))
        base += calibration_stability
        return min(95, base)

    @staticmethod
    def _margin(confidence: int) -> float:
        """Price interval half-width as fraction of estimated price."""
        if confidence >= 88: return 0.08
        if confidence >= 80: return 0.10
        if confidence >= 72: return 0.13
        return 0.16

    # ── Logging ───────────────────────────────────────────────────────────────

    def _log(self, req: PriceRequest, resp, is_rental: bool, w_xgb: float, w_knn: float) -> None:
        if not self._logger:
            return
        try:
            price  = getattr(resp, "estimatedMonthlyRent", None) or getattr(resp, "estimatedPrice", 0)
            xgb_p  = getattr(resp, "xgbRent",   None) or getattr(resp, "xgbPrice",  None)
            knn_p  = getattr(resp, "knnRent",   None) or getattr(resp, "knnPrice",  None)
            self._logger.log(
                city=req.city, district=req.district,
                property_type=req.type, surface=req.surface, bedrooms=req.bedrooms,
                xgb_price=float(xgb_p) if xgb_p else None,
                knn_price=float(knn_p) if knn_p else None,
                market_index=resp.marketIndex, final_price=float(price),
                confidence=resp.confidence, n_comparables=resp.comparablesUsed,
                is_rental=is_rental, model_version=resp.modelVersion,
                w_xgb=w_xgb, w_knn=w_knn,
            )
        except Exception as e:
            logger.debug(f"Prediction log failed: {e}")

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _safe_encode(self, encoder, value: str, fallback: str) -> int:
        classes = list(encoder.classes_)
        if value in classes:
            return int(encoder.transform([value])[0])
        lower_map = {c.lower(): c for c in classes}
        if value.lower() in lower_map:
            return int(encoder.transform([lower_map[value.lower()]])[0])
        if fallback in classes:
            return int(encoder.transform([fallback])[0])
        return 0

    def _demand(self, city: str) -> str:
        c = city.lower().strip()
        if c in HIGH_DEMAND_CITIES: return "HIGH"
        if c in LOW_DEMAND_CITIES:  return "LOW"
        return "MEDIUM"

    def _require_ready(self) -> None:
        if not self._ready:
            raise RuntimeError("PriceService not initialised")
