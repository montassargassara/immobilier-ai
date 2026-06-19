"""
Tunisia real estate geographic reference data.
Districts (neighbourhoods / quartiers) with GPS coordinates, base price per m²,
and standing level. Used both for synthetic dataset generation and for
geographic feature enrichment at prediction time.
"""

STANDING_RANK = {
    "ECONOMIQUE": 0,
    "MOYEN": 1,
    "MOYEN_PLUS": 2,
    "HAUT": 3,
    "PREMIUM": 4,
    "ULTRA_PREMIUM": 5,
}

# city → district → metadata
# sale_per_m2 / rent_per_m2 are base rates in TND; type multiplier applied on top.
DISTRICTS: dict[str, dict[str, dict]] = {
    "Tunis": {
        "Lac 1":                {"lat": 36.840, "lon": 10.228, "sale_per_m2": 3200, "rent_per_m2": 16, "standing": "HAUT"},
        "Lac 2":                {"lat": 36.847, "lon": 10.240, "sale_per_m2": 3800, "rent_per_m2": 19, "standing": "PREMIUM"},
        "Les Berges du Lac":    {"lat": 36.843, "lon": 10.235, "sale_per_m2": 4200, "rent_per_m2": 22, "standing": "PREMIUM"},
        "Jardins de Carthage":  {"lat": 36.855, "lon": 10.247, "sale_per_m2": 3500, "rent_per_m2": 18, "standing": "HAUT"},
        "Ennasr":               {"lat": 36.872, "lon": 10.188, "sale_per_m2": 2600, "rent_per_m2": 13, "standing": "MOYEN_PLUS"},
        "El Menzah":            {"lat": 36.855, "lon": 10.178, "sale_per_m2": 2800, "rent_per_m2": 14, "standing": "HAUT"},
        "El Menzah 6":          {"lat": 36.862, "lon": 10.170, "sale_per_m2": 2700, "rent_per_m2": 14, "standing": "HAUT"},
        "Montplaisir":          {"lat": 36.819, "lon": 10.182, "sale_per_m2": 2900, "rent_per_m2": 14, "standing": "HAUT"},
        "Mutuelleville":        {"lat": 36.814, "lon": 10.175, "sale_per_m2": 2600, "rent_per_m2": 13, "standing": "HAUT"},
        "El Manar":             {"lat": 36.858, "lon": 10.162, "sale_per_m2": 2500, "rent_per_m2": 13, "standing": "MOYEN_PLUS"},
        "Cité Olympique":       {"lat": 36.840, "lon": 10.168, "sale_per_m2": 2400, "rent_per_m2": 12, "standing": "MOYEN_PLUS"},
        "Belvédère":            {"lat": 36.822, "lon": 10.172, "sale_per_m2": 2200, "rent_per_m2": 11, "standing": "MOYEN"},
        "Cité El Khadra":       {"lat": 36.825, "lon": 10.160, "sale_per_m2": 2100, "rent_per_m2": 10, "standing": "MOYEN"},
        "Centre Ville":         {"lat": 36.812, "lon": 10.180, "sale_per_m2": 2300, "rent_per_m2": 12, "standing": "MOYEN_PLUS"},
        "Cite Ettahrir":        {"lat": 36.832, "lon": 10.145, "sale_per_m2": 1800, "rent_per_m2": 9,  "standing": "MOYEN"},
        "Medina":               {"lat": 36.798, "lon": 10.172, "sale_per_m2": 1600, "rent_per_m2": 8,  "standing": "ECONOMIQUE"},
        "Bab Souika":           {"lat": 36.803, "lon": 10.168, "sale_per_m2": 1400, "rent_per_m2": 7,  "standing": "ECONOMIQUE"},
        "Sidi Hassine":         {"lat": 36.810, "lon": 10.120, "sale_per_m2": 1200, "rent_per_m2": 6,  "standing": "ECONOMIQUE"},
        "Cite Ibn Khaldoun":    {"lat": 36.842, "lon": 10.152, "sale_per_m2": 1900, "rent_per_m2": 9,  "standing": "MOYEN"},
        "Cite Sportive":        {"lat": 36.828, "lon": 10.182, "sale_per_m2": 2500, "rent_per_m2": 12, "standing": "MOYEN_PLUS"},
    },
    "La Marsa": {
        "La Marsa Centre":      {"lat": 36.878, "lon": 10.321, "sale_per_m2": 3800, "rent_per_m2": 19, "standing": "PREMIUM"},
        "Marsa Plage":          {"lat": 36.882, "lon": 10.335, "sale_per_m2": 4500, "rent_per_m2": 23, "standing": "PREMIUM"},
        "La Marsa Corniche":    {"lat": 36.878, "lon": 10.340, "sale_per_m2": 4200, "rent_per_m2": 21, "standing": "PREMIUM"},
        "Sidi Daoud":           {"lat": 36.889, "lon": 10.329, "sale_per_m2": 3600, "rent_per_m2": 18, "standing": "HAUT"},
    },
    "Gammarth": {
        "Gammarth Centre":      {"lat": 36.908, "lon": 10.291, "sale_per_m2": 3500, "rent_per_m2": 17, "standing": "HAUT"},
        "Gammarth Superieur":   {"lat": 36.920, "lon": 10.278, "sale_per_m2": 4000, "rent_per_m2": 20, "standing": "PREMIUM"},
        "Bhar Lazreg":          {"lat": 36.930, "lon": 10.260, "sale_per_m2": 3200, "rent_per_m2": 16, "standing": "HAUT"},
    },
    "Carthage": {
        "Carthage Byrsa":       {"lat": 36.858, "lon": 10.323, "sale_per_m2": 4000, "rent_per_m2": 20, "standing": "PREMIUM"},
        "Carthage Hannibal":    {"lat": 36.851, "lon": 10.333, "sale_per_m2": 3800, "rent_per_m2": 19, "standing": "PREMIUM"},
        "Carthage Presidence":  {"lat": 36.862, "lon": 10.316, "sale_per_m2": 4500, "rent_per_m2": 22, "standing": "PREMIUM"},
    },
    "Sidi Bou Said": {
        "Sidi Bou Said Village":  {"lat": 36.869, "lon": 10.341, "sale_per_m2": 5000, "rent_per_m2": 25, "standing": "PREMIUM"},
        "Sidi Bou Said Corniche": {"lat": 36.865, "lon": 10.345, "sale_per_m2": 5500, "rent_per_m2": 27, "standing": "ULTRA_PREMIUM"},
    },
    "Ariana": {
        "Ariana Centre":        {"lat": 36.862, "lon": 10.193, "sale_per_m2": 2300, "rent_per_m2": 11, "standing": "MOYEN_PLUS"},
        "Ennasr 1":             {"lat": 36.875, "lon": 10.183, "sale_per_m2": 2600, "rent_per_m2": 13, "standing": "MOYEN_PLUS"},
        "Ennasr 2":             {"lat": 36.882, "lon": 10.178, "sale_per_m2": 2800, "rent_per_m2": 14, "standing": "HAUT"},
        "Ghazela":              {"lat": 36.895, "lon": 10.178, "sale_per_m2": 2200, "rent_per_m2": 11, "standing": "MOYEN_PLUS"},
        "Borj Louzir":          {"lat": 36.850, "lon": 10.197, "sale_per_m2": 2000, "rent_per_m2": 10, "standing": "MOYEN"},
        "Raoued":               {"lat": 36.898, "lon": 10.212, "sale_per_m2": 1800, "rent_per_m2": 9,  "standing": "MOYEN"},
    },
    "Ben Arous": {
        "Ben Arous Centre":     {"lat": 36.754, "lon": 10.228, "sale_per_m2": 1900, "rent_per_m2": 9,  "standing": "MOYEN"},
        "Hammam Lif":           {"lat": 36.726, "lon": 10.332, "sale_per_m2": 1800, "rent_per_m2": 9,  "standing": "MOYEN"},
        "Ezzahra":              {"lat": 36.741, "lon": 10.262, "sale_per_m2": 1700, "rent_per_m2": 8,  "standing": "MOYEN"},
        "Rades":                {"lat": 36.768, "lon": 10.272, "sale_per_m2": 2000, "rent_per_m2": 10, "standing": "MOYEN"},
        "Mhamdia":              {"lat": 36.778, "lon": 10.172, "sale_per_m2": 1500, "rent_per_m2": 7,  "standing": "ECONOMIQUE"},
    },
    "Manouba": {
        "Manouba Centre":       {"lat": 36.808, "lon": 10.096, "sale_per_m2": 1650, "rent_per_m2": 8,  "standing": "MOYEN"},
        "Douar Hicher":         {"lat": 36.818, "lon": 10.120, "sale_per_m2": 1400, "rent_per_m2": 7,  "standing": "ECONOMIQUE"},
        "Tebourba":             {"lat": 36.829, "lon": 9.842,  "sale_per_m2": 1200, "rent_per_m2": 6,  "standing": "ECONOMIQUE"},
    },
    "Sousse": {
        "Sousse Medina":        {"lat": 35.826, "lon": 10.638, "sale_per_m2": 2000, "rent_per_m2": 10, "standing": "MOYEN"},
        "Sahloul":              {"lat": 35.862, "lon": 10.605, "sale_per_m2": 2500, "rent_per_m2": 12, "standing": "HAUT"},
        "Kantaoui":             {"lat": 35.898, "lon": 10.587, "sale_per_m2": 2800, "rent_per_m2": 14, "standing": "HAUT"},
        "Khezama":              {"lat": 35.840, "lon": 10.620, "sale_per_m2": 2200, "rent_per_m2": 11, "standing": "MOYEN_PLUS"},
        "Hammam Sousse":        {"lat": 35.858, "lon": 10.608, "sale_per_m2": 2100, "rent_per_m2": 10, "standing": "MOYEN_PLUS"},
    },
    "Monastir": {
        "Monastir Centre":      {"lat": 35.778, "lon": 10.826, "sale_per_m2": 1900, "rent_per_m2": 9,  "standing": "MOYEN"},
        "Skanes":               {"lat": 35.762, "lon": 10.788, "sale_per_m2": 2200, "rent_per_m2": 11, "standing": "MOYEN_PLUS"},
        "Kantara":              {"lat": 35.779, "lon": 10.842, "sale_per_m2": 2000, "rent_per_m2": 10, "standing": "MOYEN"},
    },
    "Hammamet": {
        "Hammamet Centre":      {"lat": 36.400, "lon": 10.620, "sale_per_m2": 2500, "rent_per_m2": 13, "standing": "HAUT"},
        "Hammamet Nord":        {"lat": 36.425, "lon": 10.608, "sale_per_m2": 2800, "rent_per_m2": 14, "standing": "HAUT"},
        "Yasmine Hammamet":     {"lat": 36.378, "lon": 10.578, "sale_per_m2": 3200, "rent_per_m2": 16, "standing": "PREMIUM"},
    },
    "Nabeul": {
        "Nabeul Centre":        {"lat": 36.452, "lon": 10.735, "sale_per_m2": 1750, "rent_per_m2": 8,  "standing": "MOYEN"},
        "Dar Chaabane":         {"lat": 36.472, "lon": 10.715, "sale_per_m2": 1900, "rent_per_m2": 9,  "standing": "MOYEN"},
    },
    "Bizerte": {
        "Bizerte Centre":       {"lat": 37.274, "lon": 9.873,  "sale_per_m2": 1600, "rent_per_m2": 8,  "standing": "MOYEN"},
        "Corniche Bizerte":     {"lat": 37.280, "lon": 9.868,  "sale_per_m2": 2000, "rent_per_m2": 10, "standing": "MOYEN_PLUS"},
    },
    "Sfax": {
        "Sfax Centre":          {"lat": 34.739, "lon": 10.760, "sale_per_m2": 1700, "rent_per_m2": 8,  "standing": "MOYEN"},
        "Sakiet Ezzit":         {"lat": 34.765, "lon": 10.735, "sale_per_m2": 1900, "rent_per_m2": 9,  "standing": "MOYEN_PLUS"},
        "Route Ain":            {"lat": 34.745, "lon": 10.742, "sale_per_m2": 2000, "rent_per_m2": 10, "standing": "MOYEN_PLUS"},
        "Sfax El Jadida":       {"lat": 34.752, "lon": 10.748, "sale_per_m2": 1600, "rent_per_m2": 8,  "standing": "MOYEN"},
    },
    "Gabes": {
        "Gabes Centre":         {"lat": 33.882, "lon": 10.098, "sale_per_m2": 1100, "rent_per_m2": 5,  "standing": "MOYEN"},
    },
    "Gafsa": {
        "Gafsa Centre":         {"lat": 34.425, "lon": 8.784,  "sale_per_m2": 900,  "rent_per_m2": 4,  "standing": "ECONOMIQUE"},
    },
    "Kairouan": {
        "Kairouan Centre":      {"lat": 35.682, "lon": 10.095, "sale_per_m2": 1150, "rent_per_m2": 5,  "standing": "ECONOMIQUE"},
    },
    "Mahdia": {
        "Mahdia Centre":        {"lat": 35.505, "lon": 11.062, "sale_per_m2": 1500, "rent_per_m2": 7,  "standing": "MOYEN"},
        "Mahdia Plage":         {"lat": 35.498, "lon": 11.078, "sale_per_m2": 1900, "rent_per_m2": 9,  "standing": "MOYEN_PLUS"},
    },
    "Djerba": {
        "Midoun":               {"lat": 33.803, "lon": 10.998, "sale_per_m2": 2100, "rent_per_m2": 11, "standing": "MOYEN_PLUS"},
        "Houmt Souk":           {"lat": 33.876, "lon": 10.858, "sale_per_m2": 1900, "rent_per_m2": 9,  "standing": "MOYEN"},
        "Sidi Mahrez":          {"lat": 33.832, "lon": 11.042, "sale_per_m2": 2400, "rent_per_m2": 12, "standing": "HAUT"},
        "Aghir":                {"lat": 33.762, "lon": 10.982, "sale_per_m2": 2200, "rent_per_m2": 11, "standing": "MOYEN_PLUS"},
    },
    "Medenine": {
        "Medenine Centre":      {"lat": 33.354, "lon": 10.505, "sale_per_m2": 950,  "rent_per_m2": 4,  "standing": "ECONOMIQUE"},
    },
}

# Fallback city-level data (for cities without district breakdown)
CITIES_CONFIG = [
    {"name": "Tunis",         "sale_per_m2": 2800, "rent_per_m2": 14, "weight": 0.17, "lat": 36.818, "lon": 10.165},
    {"name": "La Marsa",      "sale_per_m2": 3500, "rent_per_m2": 17, "weight": 0.06, "lat": 36.878, "lon": 10.321},
    {"name": "Carthage",      "sale_per_m2": 3800, "rent_per_m2": 19, "weight": 0.04, "lat": 36.858, "lon": 10.323},
    {"name": "Sidi Bou Said", "sale_per_m2": 4500, "rent_per_m2": 22, "weight": 0.03, "lat": 36.869, "lon": 10.341},
    {"name": "Gammarth",      "sale_per_m2": 3200, "rent_per_m2": 16, "weight": 0.03, "lat": 36.908, "lon": 10.291},
    {"name": "Ariana",        "sale_per_m2": 2200, "rent_per_m2": 11, "weight": 0.07, "lat": 36.862, "lon": 10.193},
    {"name": "Ben Arous",     "sale_per_m2": 1900, "rent_per_m2": 9,  "weight": 0.05, "lat": 36.754, "lon": 10.228},
    {"name": "Manouba",       "sale_per_m2": 1650, "rent_per_m2": 8,  "weight": 0.04, "lat": 36.808, "lon": 10.096},
    {"name": "Sousse",        "sale_per_m2": 2200, "rent_per_m2": 11, "weight": 0.08, "lat": 35.826, "lon": 10.638},
    {"name": "Monastir",      "sale_per_m2": 1900, "rent_per_m2": 9,  "weight": 0.05, "lat": 35.778, "lon": 10.826},
    {"name": "Hammamet",      "sale_per_m2": 2500, "rent_per_m2": 13, "weight": 0.05, "lat": 36.400, "lon": 10.620},
    {"name": "Nabeul",        "sale_per_m2": 1750, "rent_per_m2": 8,  "weight": 0.04, "lat": 36.452, "lon": 10.735},
    {"name": "Bizerte",       "sale_per_m2": 1600, "rent_per_m2": 8,  "weight": 0.04, "lat": 37.274, "lon": 9.873},
    {"name": "Sfax",          "sale_per_m2": 1700, "rent_per_m2": 8,  "weight": 0.09, "lat": 34.739, "lon": 10.760},
    {"name": "Gabes",         "sale_per_m2": 1100, "rent_per_m2": 5,  "weight": 0.03, "lat": 33.882, "lon": 10.098},
    {"name": "Gafsa",         "sale_per_m2": 900,  "rent_per_m2": 4,  "weight": 0.02, "lat": 34.425, "lon": 8.784},
    {"name": "Kairouan",      "sale_per_m2": 1150, "rent_per_m2": 5,  "weight": 0.03, "lat": 35.682, "lon": 10.095},
    {"name": "Mahdia",        "sale_per_m2": 1500, "rent_per_m2": 7,  "weight": 0.03, "lat": 35.505, "lon": 11.062},
    {"name": "Djerba",        "sale_per_m2": 2100, "rent_per_m2": 11, "weight": 0.03, "lat": 33.803, "lon": 10.998},
    {"name": "Medenine",      "sale_per_m2": 950,  "rent_per_m2": 4,  "weight": 0.02, "lat": 33.354, "lon": 10.505},
]

BEACH_CITIES = {
    "la marsa", "carthage", "sidi bou said", "hammamet", "nabeul",
    "monastir", "mahdia", "djerba", "sfax", "gabes", "bizerte", "sousse",
}

HIGH_DEMAND_CITIES = {
    "tunis", "la marsa", "carthage", "sidi bou said", "gammarth", "hammamet", "djerba",
}
LOW_DEMAND_CITIES = {
    "gafsa", "tataouine", "tozeur", "kebili", "medenine", "siliana", "el kef",
}

TYPES_CONFIG = [
    {"name": "APPARTEMENT", "sale_mult": 1.00, "rent_mult": 1.00, "surface": (55, 200),  "w": 0.38, "bf": 35},
    {"name": "VILLA",       "sale_mult": 1.65, "rent_mult": 1.60, "surface": (150, 600), "w": 0.18, "bf": 50},
    {"name": "MAISON",      "sale_mult": 1.20, "rent_mult": 1.15, "surface": (80, 350),  "w": 0.15, "bf": 45},
    {"name": "STUDIO",      "sale_mult": 0.78, "rent_mult": 0.80, "surface": (25, 65),   "w": 0.12, "bf": None},
    {"name": "COMMERCIAL",  "sale_mult": 0.85, "rent_mult": 0.70, "surface": (25, 400),  "w": 0.08, "bf": None},
    {"name": "LOFT",        "sale_mult": 1.30, "rent_mult": 1.25, "surface": (60, 250),  "w": 0.05, "bf": 60},
    {"name": "TERRAIN",     "sale_mult": 0.28, "rent_mult": 0.10, "surface": (100, 3000),"w": 0.04, "bf": None},
]


def resolve_geo(city: str, district: str | None) -> dict:
    """
    Resolve geographic metadata for a city+district pair.
    Returns dict with lat, lon, sale_per_m2, rent_per_m2, standing.
    Falls back gracefully to city-level data when district is unknown.
    """
    city_districts = DISTRICTS.get(city, {})
    if district and district in city_districts:
        return city_districts[district]

    # Fuzzy match on district name
    if district:
        district_lower = district.lower().strip()
        for d_name, d_data in city_districts.items():
            if district_lower in d_name.lower() or d_name.lower() in district_lower:
                return d_data

    # Fall back to city centroid
    city_cfg = next((c for c in CITIES_CONFIG if c["name"] == city), None)
    if city_cfg:
        return {
            "lat": city_cfg["lat"],
            "lon": city_cfg["lon"],
            "sale_per_m2": city_cfg["sale_per_m2"],
            "rent_per_m2": city_cfg["rent_per_m2"],
            "standing": "MOYEN",
        }
    return {"lat": 36.818, "lon": 10.165, "sale_per_m2": 2000, "rent_per_m2": 10, "standing": "MOYEN"}
