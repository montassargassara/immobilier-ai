from pydantic import BaseModel, Field
from typing import Literal, Optional


class PriceRequest(BaseModel):
    # ── Location (required) ───────────────────────────────────────────────────
    city: str = Field(..., example="Tunis")
    country: str = Field(default="Tunisia")
    type: str = Field(..., example="APPARTEMENT")

    # ── Geographic granularity (optional — significantly improves accuracy) ────
    district: Optional[str] = Field(None, example="Lac 2")
    quartier: Optional[str] = Field(None, example="Les Berges du Lac")
    latitude: Optional[float] = Field(None, ge=-90.0, le=90.0, example=36.847)
    longitude: Optional[float] = Field(None, ge=-180.0, le=180.0, example=10.240)

    # ── Property dimensions ───────────────────────────────────────────────────
    surface: float = Field(..., gt=0, example=120.0)
    bedrooms: int = Field(default=2, ge=0, le=12)
    bathrooms: int = Field(default=1, ge=0, le=10)
    etage: int = Field(default=0, ge=0, le=50)
    parkingSpaces: int = Field(default=0, ge=0, le=10)
    anneeConstruction: Optional[int] = Field(None, ge=1900, le=2030)

    # ── Standing / quality ────────────────────────────────────────────────────
    standing: Optional[Literal["ECONOMIQUE", "MOYEN", "MOYEN_PLUS", "HAUT", "PREMIUM", "ULTRA_PREMIUM"]] = None

    # ── Amenities ─────────────────────────────────────────────────────────────
    garage: bool = False
    piscine: bool = False
    jardin: bool = False
    meuble: bool = False
    securite: bool = False
    climatisation: bool = False
    ascenseur: bool = False
    terrasse: bool = False
    residenceGardee: bool = False

    # ── Proximity (boolean) ───────────────────────────────────────────────────
    prochePlage: bool = False
    procheTransport: bool = False
    vueMer: bool = False

    # ── Proximity (distances in km — override booleans when provided) ─────────
    distanceCentreVille: Optional[float] = Field(None, ge=0.0, le=200.0)
    distancePlage: Optional[float] = Field(None, ge=0.0, le=200.0)
    distanceTransport: Optional[float] = Field(None, ge=0.0, le=50.0)

    # ── Orientation ───────────────────────────────────────────────────────────
    orientation: Optional[Literal[
        "NORD", "SUD", "EST", "OUEST",
        "NORD_EST", "NORD_OUEST", "SUD_EST", "SUD_OUEST",
    ]] = None

    # ── Time-aware pricing ────────────────────────────────────────────────────
    listingYear: Optional[int] = Field(
        None, ge=2015, le=2030,
        description="Year the property was listed/acquired; enables time-adjusted valuation",
        example=2022,
    )

    class Config:
        json_schema_extra = {
            "example": {
                "city": "Tunis",
                "district": "Lac 2",
                "latitude": 36.847,
                "longitude": 10.240,
                "type": "APPARTEMENT",
                "surface": 120,
                "bedrooms": 3,
                "bathrooms": 2,
                "standing": "HAUT",
                "garage": True,
                "ascenseur": True,
                "climatisation": True,
            }
        }


class PriceResponse(BaseModel):
    # ── Core estimate ─────────────────────────────────────────────────────────
    estimatedPrice: int
    confidence: int = Field(..., ge=0, le=100)
    minPrice: int
    maxPrice: int
    marketDemand: Literal["LOW", "MEDIUM", "HIGH"]
    pricePerM2: int
    modelVersion: str = "xgb-hybrid-v3"

    # ── Model decomposition ───────────────────────────────────────────────────
    xgbPrice: Optional[int] = None
    knnPrice: Optional[int] = None
    blendedPrice: Optional[int] = None       # before calibration
    comparablesUsed: int = 0

    # ── Calibration detail ────────────────────────────────────────────────────
    marketIndex: float = 1.0
    calibrationApplied: bool = False
    timeAdjustmentFactor: float = 1.0

    # ── Weights used ──────────────────────────────────────────────────────────
    xgbWeight: float = Field(default=0.60, description="XGBoost weight actually used")
    knnWeight: float = Field(default=0.40, description="KNN weight actually used")

    # ── Context ───────────────────────────────────────────────────────────────
    district: Optional[str] = None
    distToSeaKm: Optional[float] = None
    distToCenterKm: Optional[float] = None


class RentalPriceResponse(BaseModel):
    estimatedMonthlyRent: int
    confidence: int = Field(..., ge=0, le=100)
    minRent: int
    maxRent: int
    marketDemand: Literal["LOW", "MEDIUM", "HIGH"]
    pricePerM2: int
    modelVersion: str = "xgb-hybrid-v3"

    xgbRent: Optional[int] = None
    knnRent: Optional[int] = None
    blendedRent: Optional[int] = None
    comparablesUsed: int = 0

    marketIndex: float = 1.0
    calibrationApplied: bool = False
    timeAdjustmentFactor: float = 1.0

    xgbWeight: float = Field(default=0.60)
    knnWeight: float = Field(default=0.40)

    district: Optional[str] = None
    distToSeaKm: Optional[float] = None
    distToCenterKm: Optional[float] = None
