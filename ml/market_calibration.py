"""
Market Calibration Layer — post-model price adjustment.

Applies two multiplicative corrections on top of the XGBoost+KNN blended price:

  calibrated_price = blended_price * district_market_index * time_factor

1. district_market_index — captures prestige, supply/demand, and buyer psychology
   that are NOT fully captured by the ML feature vector.
   Value > 1.0 → premium market; < 1.0 → discount market.

2. time_factor — annual real estate appreciation in Tunisia since a baseline year.
   Normalizes comparable prices fetched from older DB entries.

Target post-calibration benchmarks (120 m², APPARTEMENT):
  Sidi Bou Said Corniche  → ~1,100,000 TND
  Lac 2                   → ~800,000  TND
  Montplaisir             → ~380,000  TND
  Sidi Hassine            → ~130,000  TND
"""
import logging
from datetime import date

logger = logging.getLogger(__name__)

# ── District-level market indices ─────────────────────────────────────────────
# Calibrated against Tunisian transaction market knowledge (2023-2025).
# Regularly review and update these values from real transaction data.

DISTRICT_MARKET_INDEX: dict[str, float] = {
    # ── Ultra-premium ─────────────────────────────────────────────────────────
    "Sidi Bou Said Corniche":   1.55,
    "Sidi Bou Said Village":    1.42,
    "Carthage Presidence":      1.38,

    # ── Premium lake district (Tunis) ─────────────────────────────────────────
    "Les Berges du Lac":        1.32,
    "Lac 2":                    1.28,
    "Jardins de Carthage":      1.22,
    "Lac 1":                    1.16,

    # ── Premium coastal ───────────────────────────────────────────────────────
    "Marsa Plage":              1.28,
    "La Marsa Corniche":        1.25,
    "Yasmine Hammamet":         1.22,
    "La Marsa Centre":          1.18,
    "Sidi Daoud":               1.12,
    "Sidi Mahrez":              1.12,

    # ── Carthage ──────────────────────────────────────────────────────────────
    "Carthage Byrsa":           1.30,
    "Carthage Hannibal":        1.25,

    # ── Gammarth ──────────────────────────────────────────────────────────────
    "Gammarth Superieur":       1.22,
    "Bhar Lazreg":              1.14,
    "Gammarth Centre":          1.10,

    # ── Prestige residential (Tunis) ──────────────────────────────────────────
    "Montplaisir":              1.10,
    "Mutuelleville":            1.08,
    "Cite Sportive":            1.07,
    "El Menzah":                1.06,
    "El Menzah 6":              1.04,
    "Ennasr 2":                 1.05,
    "Sahloul":                  1.06,
    "Kantaoui":                 1.10,
    "Hammam Nord":              1.08,
    "Hammamet Centre":          1.05,
    "Skanes":                   1.05,
    "Monastir Centre":          1.00,

    # ── Neutral / market-rate ─────────────────────────────────────────────────
    "Ariana Centre":            0.98,
    "Ennasr":                   0.96,
    "Ennasr 1":                 0.95,
    "El Manar":                 0.97,
    "Cite Olympique":           0.96,
    "Centre Ville":             0.95,
    "Cite Ibn Khaldoun":        0.94,

    # ── Below-average ─────────────────────────────────────────────────────────
    "Belvedere":                0.90,
    "Cite El Khadra":           0.88,
    "Borj Louzir":              0.87,
    "Ghazela":                  0.88,
    "Raoued":                   0.83,
    "Ben Arous Centre":         0.84,
    "Rades":                    0.86,
    "Hammam Lif":               0.84,
    "Ezzahra":                  0.82,
    "Manouba Centre":           0.80,
    "Nabeul Centre":            0.88,
    "Dar Chaabane":             0.86,
    "Bizerte Centre":           0.82,
    "Corniche Bizerte":         0.88,

    # ── Economical ────────────────────────────────────────────────────────────
    "Cite Ettahrir":            0.76,
    "Douar Hicher":             0.70,
    "Mhamdia":                  0.68,
    "Medina":                   0.72,
    "Bab Souika":               0.68,
    "Sidi Hassine":             0.58,
    "Tebourba":                 0.62,

    # ── Peripheral / interior ─────────────────────────────────────────────────
    "Sfax Centre":              0.85,
    "Sakiet Ezzit":             0.90,
    "Route Ain":                0.90,
    "Sfax El Jadida":           0.83,
    "Mahdia Centre":            0.80,
    "Mahdia Plage":             0.90,
    "Kairouan Centre":          0.65,
    "Gabes Centre":             0.62,
    "Gafsa Centre":             0.50,
    "Medenine Centre":          0.55,
    "Midoun":                   0.88,
    "Houmt Souk":               0.80,
    "Aghir":                    0.85,
}

# Fallback: city-level index when district is unknown
CITY_FALLBACK_INDEX: dict[str, float] = {
    "Tunis":         1.05,
    "La Marsa":      1.18,
    "Carthage":      1.30,
    "Sidi Bou Said": 1.42,
    "Gammarth":      1.15,
    "Ariana":        0.95,
    "Ben Arous":     0.85,
    "Manouba":       0.80,
    "Sousse":        1.02,
    "Monastir":      0.98,
    "Hammamet":      1.05,
    "Nabeul":        0.88,
    "Bizerte":       0.84,
    "Sfax":          0.88,
    "Gabes":         0.62,
    "Gafsa":         0.50,
    "Kairouan":      0.65,
    "Mahdia":        0.85,
    "Djerba":        0.92,
    "Medenine":      0.56,
}

# ── Time appreciation factors ─────────────────────────────────────────────────
# Annual appreciation of Tunisian real estate (source: CREDIF / market estimates).
# Baseline: 2019. Cumulative compound factors relative to 2019.

_ANNUAL_RATES = {2019: 0.0, 2020: 0.04, 2021: 0.06, 2022: 0.09, 2023: 0.08, 2024: 0.05, 2025: 0.04}

def _cumulative_appreciation(year: int) -> float:
    """Compound appreciation from 2019 up to `year`."""
    factor = 1.0
    for y in range(2019, min(year + 1, 2026)):
        factor *= 1.0 + _ANNUAL_RATES.get(y, 0.04)
    return factor

# Pre-computed cumulative factors (2019 base = 1.0)
_CUMULATIVE = {y: _cumulative_appreciation(y) for y in range(2019, 2026)}
_CURRENT_FACTOR = _CUMULATIVE[2024]


# ── Public API ────────────────────────────────────────────────────────────────

def get_market_index(district: str | None, city: str) -> float:
    """Return the market calibration index for a district/city."""
    if district:
        # Try exact match first
        if district in DISTRICT_MARKET_INDEX:
            return DISTRICT_MARKET_INDEX[district]
        # Fuzzy match (partial)
        d_lower = district.lower()
        for key, val in DISTRICT_MARKET_INDEX.items():
            if d_lower in key.lower() or key.lower() in d_lower:
                return val
    return CITY_FALLBACK_INDEX.get(city, 1.0)


def get_time_factor(listing_year: int | None) -> float:
    """
    Returns how much prices have appreciated from `listing_year` to today.
    Use to normalize a comparable price from the past to current market value.
    A listing from 2021 should be scaled up by 1 + cumulative growth from 2021→2024.
    """
    if listing_year is None:
        return 1.0
    listing_year = max(2019, min(listing_year, 2025))
    from_factor = _CUMULATIVE.get(listing_year, _CURRENT_FACTOR)
    return _CURRENT_FACTOR / from_factor


def calibrate(
    blended_price: float,
    district: str | None,
    city: str,
    listing_year: int | None = None,
) -> tuple[float, float, float]:
    """
    Apply market calibration and time adjustment to a blended price.

    Returns:
        (calibrated_price, market_index, time_factor)
    """
    market_idx  = get_market_index(district, city)
    time_factor = get_time_factor(listing_year)
    calibrated  = blended_price * market_idx * time_factor
    logger.debug(
        f"Calibration — district={district or city} idx={market_idx:.3f} "
        f"time={time_factor:.3f} raw={blended_price:,.0f} => {calibrated:,.0f}"
    )
    return calibrated, market_idx, time_factor
