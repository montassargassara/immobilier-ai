"""
Production-grade comparable properties engine.

Pipeline:
  1. FILTER  — same type + within GPS radius + ±40 % of ML reference price
  2. SCORE   — weighted combination of geo distance, surface delta, bedrooms match
  3. CLEAN   — IQR outlier removal on candidate prices
  4. AGGREGATE — weighted median (more robust than mean against extremes)

This replaces the naive global KNN approach with structured market retrieval,
identical in spirit to Zillow's "comp selection" algorithm.
"""
import logging
import math
import statistics
from typing import Optional

import numpy as np
import pandas as pd

from app.config import settings
from app.schemas.price import PriceRequest

logger = logging.getLogger(__name__)


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    R = 6371.0
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = (math.sin(dlat / 2) ** 2
         + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2))
         * math.sin(dlon / 2) ** 2)
    return R * 2 * math.asin(math.sqrt(max(0.0, a)))


def _weighted_median(prices: list[float], weights: list[float]) -> float:
    """Weighted median — more robust than weighted mean against outlier extremes."""
    if not prices:
        return 0.0
    if len(prices) == 1:
        return prices[0]
    sorted_pairs = sorted(zip(prices, weights), key=lambda x: x[0])
    total_w = sum(weights)
    cumulative = 0.0
    for price, w in sorted_pairs:
        cumulative += w
        if cumulative >= total_w / 2:
            return price
    return sorted_pairs[-1][0]


def _iqr_filter(prices: list[float], lower: float = 0.10, upper: float = 0.90) -> list[bool]:
    """Return a boolean mask keeping prices within the [lower, upper] quantile."""
    if len(prices) < 4:
        return [True] * len(prices)
    arr = np.array(prices)
    lo  = np.quantile(arr, lower)
    hi  = np.quantile(arr, upper)
    return [(lo <= p <= hi) for p in prices]


class ComparableEngine:
    """
    Structured comparable property retrieval.
    Loaded once at startup; `reload()` refreshes from the database.
    Thread-safe reads (DataFrame is immutable after build).
    """

    def __init__(self):
        self._df: Optional[pd.DataFrame] = None
        self._ready: bool = False

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    def initialize(self) -> None:
        try:
            df = self._load_properties()
            if df is None or len(df) < 5:
                logger.warning("ComparableEngine: insufficient DB data — engine disabled")
                return
            self._df = df.reset_index(drop=True)
            self._ready = True
            logger.info(f"ComparableEngine: {len(self._df)} properties indexed")
        except Exception as e:
            logger.error(f"ComparableEngine init failed: {e}", exc_info=True)

    def is_ready(self) -> bool:
        return self._ready

    def reload(self) -> None:
        self._ready = False
        self.initialize()

    # ── Public estimation ─────────────────────────────────────────────────────

    def estimate(
        self,
        req: PriceRequest,
        is_rental: bool,
        reference_price: float | None = None,
    ) -> tuple[Optional[float], int]:
        """
        Returns (weighted_median_price, n_comparables_used).
        reference_price — ML prediction used to bound ±40 % price filter.
        """
        if not self._ready or self._df is None:
            return None, 0

        lat = req.latitude  or self._city_lat(req.city)
        lon = req.longitude or self._city_lon(req.city)

        candidates = self._filter(req, lat, lon, is_rental, reference_price)
        if not candidates:
            return None, 0

        prices  = [c["price"]  for c in candidates]
        weights = [c["weight"] for c in candidates]

        # IQR cleaning on candidate prices
        keep = _iqr_filter(prices, lower=0.10, upper=0.90)
        prices  = [p for p, k in zip(prices,  keep) if k]
        weights = [w for w, k in zip(weights, keep) if k]

        if not prices:
            return None, 0

        estimate = _weighted_median(prices, weights)
        return estimate, len(prices)

    # ── Filter + Score ────────────────────────────────────────────────────────

    def _filter(
        self,
        req: PriceRequest,
        lat: float,
        lon: float,
        is_rental: bool,
        reference_price: float | None,
    ) -> list[dict]:
        """
        Multi-stage filtering:
          Stage 1: type match (strict) + GPS radius (strict)
          Stage 2: price range ±40 % of reference_price (when available)
          Stage 3: score and rank remaining candidates
        """
        price_col = "price_rent" if is_rental else "price_sale"
        df = self._df
        ptype = req.type.upper()
        surf  = req.surface
        beds  = req.bedrooms

        # Stage 1: type + radius
        results = []
        for _, row in df.iterrows():
            price = float(row.get(price_col, 0) or 0)
            if price <= 0:
                continue
            if row["type"].upper() != ptype:
                continue
            row_lat = float(row["latitude"])
            row_lon = float(row["longitude"])
            geo_dist = _haversine_km(lat, lon, row_lat, row_lon)
            if geo_dist > settings.knn_max_distance_km:
                continue

            # Stage 2: optional price range filter
            if reference_price and reference_price > 0:
                tol = settings.knn_price_tolerance
                if price < reference_price * (1 - tol) or price > reference_price * (1 + tol):
                    continue

            # Stage 3: composite score
            weight = self._score(price, geo_dist, surf, beds, row)
            results.append({"price": price, "weight": weight, "geo_dist": geo_dist})

        if not results:
            return results

        # Sort descending by weight, take top N
        results.sort(key=lambda x: x["weight"], reverse=True)
        return results[: settings.knn_neighbors]

    def _score(
        self,
        price: float,
        geo_dist: float,
        req_surf: float,
        req_beds: int,
        row: pd.Series,
    ) -> float:
        """
        Composite similarity score (higher = better comparable).
        Components:
          - Geographic proximity (highest weight)
          - Surface similarity
          - Bedrooms match
        """
        geo_score  = 1.0 / (1.0 + geo_dist * 2)      # drops fast with distance

        row_surf   = float(row.get("surface", req_surf) or req_surf)
        surf_delta = abs(row_surf - req_surf) / max(req_surf, 1.0)
        surf_score = max(0.0, 1.0 - surf_delta)

        row_beds   = int(row.get("bedrooms", req_beds) or req_beds)
        bed_diff   = abs(row_beds - req_beds)
        bed_score  = 1.0 if bed_diff == 0 else (0.65 if bed_diff == 1 else (0.35 if bed_diff == 2 else 0.1))

        return geo_score * 3.0 + surf_score * 2.0 + bed_score * 1.0

    # ── Data loading ──────────────────────────────────────────────────────────

    def _load_properties(self) -> Optional[pd.DataFrame]:
        try:
            import mysql.connector
            conn = mysql.connector.connect(
                host=settings.db_host, port=settings.db_port,
                database=settings.db_name, user=settings.db_user,
                password=settings.db_password, connection_timeout=5,
            )
            cur = conn.cursor()

            def _has(col: str) -> bool:
                cur.execute(
                    "SELECT COUNT(*) FROM information_schema.columns "
                    "WHERE table_schema=%s AND table_name='properties' AND column_name=%s",
                    (settings.db_name, col),
                )
                return cur.fetchone()[0] > 0

            lat_expr = "COALESCE(latitude,  36.818)" if _has("latitude")  else "36.818"
            lon_expr = "COALESCE(longitude, 10.165)" if _has("longitude") else "10.165"
            cur.close()

            query = f"""
                SELECT
                    id, city, type,
                    {lat_expr}                  AS latitude,
                    {lon_expr}                  AS longitude,
                    surface,
                    COALESCE(nb_chambres, 0)    AS bedrooms,
                    COALESCE(prix_vente,    0)  AS price_sale,
                    COALESCE(prix_location, 0)  AS price_rent
                FROM properties
                WHERE is_active = 1
                  AND statut IN ('DISPONIBLE', 'VENDU', 'LOUE')
                  AND surface IS NOT NULL AND surface > 0
                  AND city IS NOT NULL AND type IS NOT NULL
                  AND (prix_vente > 0 OR prix_location > 0)
            """
            df = pd.read_sql(query, conn)
            conn.close()

            if len(df) < 5:
                return None

            df["surface"]   = df["surface"].astype(float)
            df["bedrooms"]  = df["bedrooms"].fillna(0).astype(int)
            df["latitude"]  = df["latitude"].astype(float)
            df["longitude"] = df["longitude"].astype(float)
            df["type"]      = df["type"].str.upper()
            return df
        except Exception as e:
            logger.warning(f"ComparableEngine DB load failed: {e}")
            return None

    # ── Geo helpers ───────────────────────────────────────────────────────────

    def _city_lat(self, city: str) -> float:
        from ml.geo_data import CITIES_CONFIG
        cfg = next((c for c in CITIES_CONFIG if c["name"].lower() == city.lower()), None)
        return cfg["lat"] if cfg else 36.818

    def _city_lon(self, city: str) -> float:
        from ml.geo_data import CITIES_CONFIG
        cfg = next((c for c in CITIES_CONFIG if c["name"].lower() == city.lower()), None)
        return cfg["lon"] if cfg else 10.165
