"""
Generates realistic synthetic Tunisian real estate datasets with full geographic
granularity (district, GPS coordinates). Real MySQL data is preferred and
quadrupled when available; synthetic data is the fallback only.
"""
import logging
import numpy as np
import pandas as pd
from typing import Optional

from ml.geo_data import (
    CITIES_CONFIG, DISTRICTS, TYPES_CONFIG, BEACH_CITIES,
    STANDING_RANK, resolve_geo,
)

logger = logging.getLogger(__name__)

BOOL_AMENITY_COLS = [
    "garage", "piscine", "jardin", "meuble",
    "prochePlage", "procheTransport", "securite", "climatisation",
    "ascenseur", "terrasse", "residenceGardee", "vueMer",
]


def _bool(p: float, rng) -> bool:
    return bool(rng.random() < p)


def _amenity_bonus(row: dict, is_rental: bool) -> float:
    bonus = 0.0
    if row["piscine"]:           bonus += 0.12
    if row["garage"]:            bonus += 0.05
    if row["jardin"]:            bonus += 0.06
    if row["climatisation"]:     bonus += 0.04
    if row["securite"]:          bonus += 0.03
    if row["ascenseur"]:         bonus += 0.02
    if row["terrasse"]:          bonus += 0.03
    if row["residenceGardee"]:   bonus += 0.04
    if row["vueMer"]:            bonus += 0.10
    if row["meuble"] and is_rental: bonus += 0.20
    if row["prochePlage"]:       bonus += 0.08
    if row["procheTransport"]:   bonus += 0.03
    if row["parkingSpaces"] > 0: bonus += 0.03 * row["parkingSpaces"]
    if row["bathrooms"] > 1:     bonus += 0.03
    return bonus


def _build_row(city_cfg: dict, district_name: str, district_cfg: dict,
               type_cfg: dict, is_rental: bool, rng) -> dict:
    s_min, s_max = type_cfg["surface"]
    surface = round(rng.uniform(s_min, s_max), 1)

    bf = type_cfg["bf"]
    bedrooms, bathrooms = 0, 1
    if bf is not None:
        bedrooms = max(1, int(surface / bf) + rng.randint(-1, 2))
        bedrooms = min(bedrooms, 10)
        bathrooms = max(1, bedrooms - 1 + rng.randint(0, 2))

    ptype     = type_cfg["name"]
    city_name = city_cfg["name"]
    city_lower = city_name.lower()
    is_beach   = city_lower in BEACH_CITIES
    is_villa   = ptype in ("VILLA", "MAISON")
    is_apt     = ptype in ("APPARTEMENT", "STUDIO", "LOFT")
    is_coastal = district_cfg.get("sale_per_m2", 0) >= 3500

    row = {
        "city":              city_name,
        "country":           "Tunisia",
        "type":              ptype,
        "district":          district_name,
        "latitude":          district_cfg["lat"] + rng.uniform(-0.005, 0.005),
        "longitude":         district_cfg["lon"] + rng.uniform(-0.005, 0.005),
        "surface":           surface,
        "bedrooms":          bedrooms,
        "bathrooms":         bathrooms,
        "etage":             int(rng.randint(0, 10)) if is_apt else 0,
        "parkingSpaces":     int(rng.choice([0, 1, 2, 3], p=[0.2, 0.5, 0.2, 0.1])),
        "anneeConstruction": int(rng.randint(1980, 2025)),
        "standing":          district_cfg.get("standing", "MOYEN"),
        "standing_enc":      STANDING_RANK.get(district_cfg.get("standing", "MOYEN"), 1),
        "garage":            _bool(0.5 if is_villa else 0.2, rng),
        "piscine":           _bool(0.6 if is_villa else 0.1, rng),
        "jardin":            _bool(0.7 if is_villa else 0.15, rng),
        "meuble":            _bool(0.3 if is_rental else 0.15, rng),
        "securite":          _bool(0.7 if is_villa else 0.35, rng),
        "climatisation":     _bool(0.75, rng),
        "ascenseur":         _bool(0.6 if is_apt and bedrooms > 0 else 0.1, rng),
        "terrasse":          _bool(0.4 if is_villa else 0.25, rng),
        "residenceGardee":   _bool(0.5 if is_villa else 0.2, rng),
        "vueMer":            _bool(0.7 if is_coastal else 0.05, rng),
        "prochePlage":       _bool(0.85 if is_beach else 0.05, rng),
        "procheTransport":   _bool(0.75 if city_lower in {"tunis", "ariana", "sousse"} else 0.4, rng),
        "distanceCentreVille": round(rng.uniform(0.5, 25.0), 1),
        "distancePlage":       round(rng.uniform(0.1, 5.0) if is_beach else rng.uniform(5.0, 80.0), 1),
        "distanceTransport":   round(rng.uniform(0.1, 3.0), 1),
    }

    bonus       = _amenity_bonus(row, is_rental)
    noise       = rng.normal(1.0, 0.12)
    age_penalty = max(0.0, (2024 - row["anneeConstruction"]) / 100 * 0.15)

    if is_rental:
        base  = district_cfg["rent_per_m2"] * type_cfg["rent_mult"] * surface
        price = max(200, round(base * (1 + bonus - age_penalty * 0.5) * noise / 50) * 50)
    else:
        base  = district_cfg["sale_per_m2"] * type_cfg["sale_mult"] * surface
        price = max(15_000, round(base * (1 + bonus - age_penalty) * noise / 500) * 500)

    row["price"] = float(price)
    return row


def _generate(n: int, is_rental: bool, seed: int) -> pd.DataFrame:
    rng = np.random.RandomState(seed)

    city_names   = [c["name"] for c in CITIES_CONFIG]
    city_weights = np.array([c["weight"] for c in CITIES_CONFIG])
    city_weights /= city_weights.sum()
    city_map = {c["name"]: c for c in CITIES_CONFIG}

    type_cfgs    = TYPES_CONFIG if not is_rental else [t for t in TYPES_CONFIG if t["name"] != "TERRAIN"]
    type_names   = [t["name"] for t in type_cfgs]
    type_weights = np.array([t["w"] for t in type_cfgs])
    type_weights /= type_weights.sum()
    type_map = {t["name"]: t for t in type_cfgs}

    rows = []
    for _ in range(n):
        city      = rng.choice(city_names, p=city_weights)
        ptype     = rng.choice(type_names, p=type_weights)
        city_cfg  = city_map[city]
        c_dists   = DISTRICTS.get(city, {})

        if c_dists:
            d_name = rng.choice(list(c_dists.keys()))
            d_cfg  = c_dists[d_name]
        else:
            d_name = city
            d_cfg  = {
                "lat": city_cfg["lat"], "lon": city_cfg["lon"],
                "sale_per_m2": city_cfg["sale_per_m2"],
                "rent_per_m2": city_cfg["rent_per_m2"],
                "standing": "MOYEN",
            }

        rows.append(_build_row(city_cfg, d_name, d_cfg, type_map[ptype], is_rental, rng))

    return pd.DataFrame(rows)


def generate_sale_dataset(n: int = 2000, seed: int = 42) -> pd.DataFrame:
    return _generate(n, is_rental=False, seed=seed)


def generate_rental_dataset(n: int = 1500, seed: int = 77) -> pd.DataFrame:
    return _generate(n, is_rental=True, seed=seed)


def _column_exists(cursor, db_name: str, table: str, column: str) -> bool:
    cursor.execute(
        "SELECT COUNT(*) FROM information_schema.columns "
        "WHERE table_schema=%s AND table_name=%s AND column_name=%s",
        (db_name, table, column),
    )
    return cursor.fetchone()[0] > 0


def load_from_mysql(db_host, db_port, db_name, db_user, db_password,
                    is_rental: bool = False) -> Optional[pd.DataFrame]:
    try:
        import mysql.connector
        conn = mysql.connector.connect(
            host=db_host, port=db_port, database=db_name,
            user=db_user, password=db_password, connection_timeout=5,
        )
        cur = conn.cursor()

        # Build optional column expressions safely
        def _col(col, alias, default):
            if _column_exists(cur, db_name, "properties", col):
                return f"COALESCE({col}, {default}) AS {alias}"
            return f"{default} AS {alias}"

        district_expr = "city AS district" if not _column_exists(cur, db_name, "properties", "district") \
                        else "COALESCE(district, city) AS district"

        price_col  = "prix_location AS price" if is_rental else "prix_vente AS price"
        price_cond = "prix_location IS NOT NULL AND prix_location > 0" if is_rental \
                     else "prix_vente IS NOT NULL AND prix_vente > 0"

        query = f"""
            SELECT
                city, country, type,
                {district_expr},
                {_col('latitude',             'latitude',          '36.818')},
                {_col('longitude',            'longitude',         '10.165')},
                surface,
                nb_chambres                           AS bedrooms,
                {_col('nb_salles_de_bain',    'bathrooms',         '1')},
                {_col('etage',                'etage',             '0')},
                {_col('parking_spaces',       'parkingSpaces',     '0')},
                {_col('annee_construction',   'anneeConstruction', '2000')},
                {_col('garage',               'garage',            '0')},
                {_col('piscine',              'piscine',           '0')},
                {_col('jardin',               'jardin',            '0')},
                {_col('meuble',               'meuble',            '0')},
                {_col('securite',             'securite',          '0')},
                {_col('climatisation',        'climatisation',     '0')},
                {_col('ascenseur',            'ascenseur',         '0')},
                {_col('terrasse',             'terrasse',          '0')},
                {_col('residence_gardee',     'residenceGardee',   '0')},
                {_col('vue_mer',              'vueMer',            '0')},
                {_col('proche_plage',         'prochePlage',       '0')},
                {_col('proche_transport',     'procheTransport',   '0')},
                {_col('distance_centre_ville','distanceCentreVille','5.0')},
                {_col('distance_plage',       'distancePlage',     '20.0')},
                {_col('distance_transport',   'distanceTransport', '1.0')},
                {price_col}
            FROM properties
            WHERE is_active = 1
              AND statut IN ('DISPONIBLE', 'VENDU', 'LOUE')
              AND {price_cond}
              AND surface IS NOT NULL AND surface > 0
              AND city IS NOT NULL AND type IS NOT NULL
        """
        cur.close()
        df = pd.read_sql(query, conn)
        conn.close()

        df = df.dropna(subset=["city", "type", "surface", "price"])
        df["bedrooms"] = df["bedrooms"].fillna(0).astype(int)
        df["country"]  = df["country"].fillna("Tunisia")
        for col in BOOL_AMENITY_COLS:
            if col in df.columns:
                df[col] = df[col].fillna(0).astype(bool)

        def _standing(row):
            return resolve_geo(row["city"], row.get("district")).get("standing", "MOYEN")

        df["standing"]     = df.apply(_standing, axis=1)
        df["standing_enc"] = df["standing"].map(STANDING_RANK).fillna(1).astype(int)

        logger.info(f"Loaded {len(df)} real {'rental' if is_rental else 'sale'} rows from MySQL")
        return df if len(df) >= 10 else None
    except Exception as e:
        logger.warning(f"Could not load MySQL data: {e}")
        return None


def build_sale_training_set(db_host="localhost", db_port=3306, db_name="immobilierdttb",
                             db_user="root", db_password="") -> pd.DataFrame:
    synthetic = generate_sale_dataset(2000)
    real = load_from_mysql(db_host, db_port, db_name, db_user, db_password, is_rental=False)
    if real is not None and len(real) > 0:
        combined = pd.concat([synthetic, pd.concat([real] * 4, ignore_index=True)], ignore_index=True)
        logger.info(f"Sale training: {len(combined)} total ({len(real)} real ×4 + {len(synthetic)} synthetic)")
        return combined
    logger.info("Sale training: synthetic-only fallback")
    return synthetic


def build_rental_training_set(db_host="localhost", db_port=3306, db_name="immobilierdttb",
                               db_user="root", db_password="") -> pd.DataFrame:
    synthetic = generate_rental_dataset(1500)
    real = load_from_mysql(db_host, db_port, db_name, db_user, db_password, is_rental=True)
    if real is not None and len(real) > 0:
        combined = pd.concat([synthetic, pd.concat([real] * 4, ignore_index=True)], ignore_index=True)
        logger.info(f"Rental training: {len(combined)} total ({len(real)} real ×4 + {len(synthetic)} synthetic)")
        return combined
    logger.info("Rental training: synthetic-only fallback")
    return synthetic
