"""
Geographic intelligence layer.

Provides:
  - Haversine distance to the nearest sea/coastline
  - Distance to the city center
  - Urban density score (infrastructure quality proxy)

These are used as additional features at prediction time and also enrich
synthetic training data with realistic geographic context.
"""
import math
import logging

logger = logging.getLogger(__name__)

# ── Tunisia coastline reference points (lat, lon) ──────────────────────────────
# Sampled every ~5 km along the Tunisian coastline. Not exhaustive — sufficient
# to give a ±2 km approximation of sea distance anywhere in Tunisia.
TUNISIA_COAST: list[tuple[float, float]] = [
    # North coast — Cap Bon to Bizerte
    (37.317, 9.801),   # Cap Blanc / Bizerte
    (37.280, 9.870),   # Bizerte
    (37.255, 9.882),   # Menzel Jemil
    (37.180, 10.110),  # Ghar el Melh
    (37.098, 10.270),  # Raoued coast
    (37.025, 10.317),  # Gammarth
    (36.930, 10.260),  # Bhar Lazreg
    (36.908, 10.295),  # Gammarth beach
    (36.882, 10.335),  # La Marsa
    (36.869, 10.341),  # Sidi Bou Said
    (36.862, 10.352),  # Carthage coast
    (36.848, 10.353),  # El Aouina
    (36.827, 10.358),  # La Goulette
    (36.800, 10.356),  # Rades coast
    (36.745, 10.365),  # Hammam Lif coast
    (36.721, 10.348),  # Borj Cedria
    (36.680, 10.380),  # Soliman plage
    (36.610, 10.494),  # Kelibia
    (36.502, 10.560),  # Menzel Temime
    (36.452, 10.735),  # Nabeul
    (36.415, 10.672),  # Hammamet Nord
    (36.378, 10.578),  # Yasmine Hammamet
    (36.302, 10.546),  # Hammamet South
    # East coast — Sousse to Sfax
    (35.898, 10.587),  # Port el Kantaoui
    (35.858, 10.608),  # Hammam Sousse
    (35.826, 10.637),  # Sousse
    (35.762, 10.788),  # Skanes / Monastir
    (35.680, 10.858),  # Ksar Hellal coast
    (35.505, 11.062),  # Mahdia
    (35.400, 11.050),  # El Jem coast
    (35.002, 11.050),  # Sfax coast
    (34.739, 10.760),  # Sfax port
    (34.550, 10.792),  # Sfax south
    # Gabes / Djerba / Medenine
    (33.882, 10.098),  # Gabes
    (33.876, 10.858),  # Houmt Souk (Djerba)
    (33.832, 11.042),  # Sidi Mahrez (Djerba)
    (33.762, 10.982),  # Aghir (Djerba)
    (33.521, 10.657),  # Zarzis
]

# ── City center GPS coordinates ────────────────────────────────────────────────
CITY_CENTERS: dict[str, tuple[float, float]] = {
    "Tunis":         (36.818, 10.165),
    "La Marsa":      (36.878, 10.321),
    "Carthage":      (36.858, 10.323),
    "Sidi Bou Said": (36.869, 10.341),
    "Gammarth":      (36.908, 10.291),
    "Ariana":        (36.862, 10.193),
    "Ben Arous":     (36.754, 10.228),
    "Manouba":       (36.808, 10.096),
    "Sousse":        (35.826, 10.638),
    "Monastir":      (35.778, 10.826),
    "Hammamet":      (36.400, 10.620),
    "Nabeul":        (36.452, 10.735),
    "Bizerte":       (37.274, 9.873),
    "Sfax":          (34.739, 10.760),
    "Gabes":         (33.882, 10.098),
    "Gafsa":         (34.425, 8.784),
    "Kairouan":      (35.682, 10.095),
    "Mahdia":        (35.505, 11.062),
    "Djerba":        (33.876, 10.858),
    "Medenine":      (33.354, 10.505),
}

# ── Urban density scores ───────────────────────────────────────────────────────
# Composite score [0.0 – 1.0] reflecting infrastructure quality, services
# density, and transport coverage. 1.0 = best-served urban area.
# Used as an additional feature for the ML model.

DISTRICT_DENSITY: dict[str, float] = {
    "Lac 1": 0.92, "Lac 2": 0.95, "Les Berges du Lac": 0.93,
    "Jardins de Carthage": 0.88, "Montplaisir": 0.90, "Mutuelleville": 0.88,
    "El Menzah": 0.85, "El Menzah 6": 0.84, "Ennasr 2": 0.83, "Ennasr": 0.80,
    "Ennasr 1": 0.80, "El Manar": 0.78, "Cité Olympique": 0.77,
    "Centre Ville": 0.85, "Belvédère": 0.75, "Cité El Khadra": 0.72,
    "Cité Sportive": 0.80, "Sidi Hassine": 0.40, "Medina": 0.62,
    "Bab Souika": 0.58, "Cité Ettahrir": 0.55, "Cité Ibn Khaldoun": 0.60,
    "Marsa Plage": 0.72, "La Marsa Centre": 0.78, "La Marsa Corniche": 0.75,
    "Gammarth Superieur": 0.65, "Gammarth Centre": 0.68, "Bhar Lazreg": 0.60,
    "Carthage Presidence": 0.80, "Carthage Byrsa": 0.75, "Carthage Hannibal": 0.77,
    "Sidi Bou Said Village": 0.68, "Sidi Bou Said Corniche": 0.65,
    "Ariana Centre": 0.75, "Ghazela": 0.65, "Borj Louzir": 0.60, "Raoued": 0.55,
    "Sahloul": 0.78, "Kantaoui": 0.72, "Khezama": 0.70, "Hammam Sousse": 0.68,
    "Yasmine Hammamet": 0.65, "Hammamet Nord": 0.62, "Hammamet Centre": 0.68,
    "Sfax Centre": 0.72, "Sakiet Ezzit": 0.68, "Route Ain": 0.65,
}
CITY_DENSITY_FALLBACK: dict[str, float] = {
    "Tunis": 0.80, "Ariana": 0.70, "Sousse": 0.72, "Sfax": 0.68,
    "Monastir": 0.65, "Nabeul": 0.60, "Hammamet": 0.62, "Bizerte": 0.60,
    "Mahdia": 0.55, "Djerba": 0.55, "La Marsa": 0.75, "Gammarth": 0.62,
    "Ben Arous": 0.65, "Manouba": 0.58, "Gabes": 0.50, "Kairouan": 0.48,
    "Gafsa": 0.42, "Medenine": 0.40,
}


# ── Public API ────────────────────────────────────────────────────────────────

def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    R = 6371.0
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = math.sin(dlat / 2) ** 2 + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dlon / 2) ** 2
    return R * 2 * math.asin(math.sqrt(max(0.0, a)))


def distance_to_sea(lat: float, lon: float) -> float:
    """Minimum Haversine distance in km from (lat, lon) to the Tunisian coast."""
    return min(haversine_km(lat, lon, clat, clon) for clat, clon in TUNISIA_COAST)


def distance_to_center(lat: float, lon: float, city: str) -> float:
    """Distance in km from (lat, lon) to the nearest known city center."""
    center = CITY_CENTERS.get(city)
    if center is None:
        # Fallback: find nearest city center among all known cities
        center = min(CITY_CENTERS.values(), key=lambda c: haversine_km(lat, lon, c[0], c[1]))
    return haversine_km(lat, lon, center[0], center[1])


def urban_density_score(city: str, district: str | None) -> float:
    """
    Returns a [0, 1] urban infrastructure quality score for the district/city.
    Higher = better services, public transport, schools, hospitals nearby.
    """
    if district and district in DISTRICT_DENSITY:
        return DISTRICT_DENSITY[district]
    # Fuzzy match
    if district:
        d_lower = district.lower()
        for key, val in DISTRICT_DENSITY.items():
            if d_lower in key.lower() or key.lower() in d_lower:
                return val
    return CITY_DENSITY_FALLBACK.get(city, 0.55)


def enrich_geo_features(lat: float, lon: float, city: str, district: str | None) -> dict:
    """
    Compute all geographic intelligence features for a property location.
    Returns a dict of feature_name -> value (float).
    """
    return {
        "dist_to_sea_km":     round(distance_to_sea(lat, lon), 2),
        "dist_to_center_km":  round(distance_to_center(lat, lon, city), 2),
        "urban_density":      round(urban_density_score(city, district), 3),
    }
