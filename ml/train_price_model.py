"""
Trains TWO XGBoost models with outlier-cleaned data and registers results.

  price_model_sale.pkl    → predict SALE price
  price_model_rental.pkl  → predict RENTAL price (monthly)

Run standalone:  python -m ml.train_price_model
"""
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import joblib
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

from ml.generate_dataset import build_sale_training_set, build_rental_training_set
from ml.outlier_detector import clean_training_data
from ml.model_registry import ModelRegistry
from ml.geo_data import STANDING_RANK
from app.config import settings

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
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

BOOL_COLS = [
    "garage", "piscine", "jardin", "meuble",
    "securite", "climatisation", "ascenseur", "terrasse", "residenceGardee",
    "vueMer", "prochePlage", "procheTransport",
]


def _safe_label_encode(le: LabelEncoder, series: pd.Series, fallback: str) -> pd.Series:
    classes = set(le.classes_)
    def _enc(v):
        v = str(v).strip()
        if v in classes:
            return int(le.transform([v])[0])
        if fallback in classes:
            return int(le.transform([fallback])[0])
        return 0
    return series.apply(_enc)


def _prepare(df: pd.DataFrame, le_city: LabelEncoder, le_district: LabelEncoder,
             le_type: LabelEncoder, fit: bool = True):
    df = df.copy()

    if fit:
        df["city_enc"]     = le_city.fit_transform(df["city"].str.strip())
        df["district_enc"] = le_district.fit_transform(df["district"].fillna(df["city"]).str.strip())
        df["type_enc"]     = le_type.fit_transform(df["type"].str.strip().str.upper())
    else:
        df["city_enc"]     = _safe_label_encode(le_city,     df["city"],     "Tunis")
        df["district_enc"] = _safe_label_encode(
            le_district, df["district"].fillna(df["city"]),
            df["city"].iloc[0] if len(df) else "Tunis",
        )
        df["type_enc"]     = _safe_label_encode(le_type,     df["type"].str.upper(), "APPARTEMENT")

    df["age_building"] = (2024 - df["anneeConstruction"].fillna(2000)).clip(lower=0)

    for col in BOOL_COLS:
        if col not in df.columns:
            df[col] = 0
        df[col] = df[col].fillna(0).astype(int)

    if "standing_enc" not in df.columns:
        df["standing_enc"] = 1
    df["standing_enc"] = df["standing_enc"].fillna(1).astype(int)

    for col in ["latitude", "longitude", "distanceCentreVille", "distancePlage", "distanceTransport"]:
        if col not in df.columns:
            df[col] = 0.0
        df[col] = df[col].fillna(0.0).astype(float)

    for col in ["bathrooms", "etage", "parkingSpaces"]:
        if col not in df.columns:
            df[col] = 0
        df[col] = df[col].fillna(0).astype(float)

    X = df[FEATURE_COLS].values.astype(float)
    y = df["price"].values.astype(float)
    return X, y


def _extract_feature_importance(model, top_n: int = 15) -> dict:
    try:
        scores = model.feature_importances_
        pairs = sorted(zip(FEATURE_COLS, scores), key=lambda x: -x[1])
        return {k: round(float(v), 5) for k, v in pairs[:top_n]}
    except Exception:
        return {}


def _train_xgb(X_train, y_train, X_test, y_test, label: str):
    try:
        import xgboost as xgb
        logger.info(f"  Training XGBoost ({label}) — {len(X_train)} samples …")
        model = xgb.XGBRegressor(
            n_estimators=600,
            max_depth=7,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.80,
            reg_alpha=0.5,
            reg_lambda=1.0,
            min_child_weight=3,
            tree_method="hist",
            random_state=42,
            n_jobs=-1,
            verbosity=0,
        )
        model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
        preds = model.predict(X_test)
        mae   = mean_absolute_error(y_test, preds)
        r2    = r2_score(y_test, preds)
        logger.info(f"  XGBoost {label}   MAE={mae:,.0f} | R2={r2:.4f}")
        return model, mae, r2
    except ImportError:
        logger.warning("XGBoost not available — falling back to LightGBM")
        return _train_lgbm(X_train, y_train, X_test, y_test, label)


def _train_lgbm(X_train, y_train, X_test, y_test, label: str):
    import lightgbm as lgb
    logger.info(f"  Training LightGBM ({label}) …")
    model = lgb.LGBMRegressor(
        n_estimators=600, max_depth=7, learning_rate=0.05,
        subsample=0.85, colsample_bytree=0.80, random_state=42, n_jobs=-1, verbosity=-1,
    )
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    mae   = mean_absolute_error(y_test, preds)
    r2    = r2_score(y_test, preds)
    logger.info(f"  LightGBM {label}   MAE={mae:,.0f} | R2={r2:.4f}")
    return model, mae, r2


def train(save_dir: Path = settings.models_dir) -> dict:
    save_dir.mkdir(parents=True, exist_ok=True)

    # ── Build raw training sets ───────────────────────────────────────────────
    sale_df = build_sale_training_set(
        settings.db_host, settings.db_port, settings.db_name,
        settings.db_user, settings.db_password,
    )
    rental_df = build_rental_training_set(
        settings.db_host, settings.db_port, settings.db_name,
        settings.db_user, settings.db_password,
    )

    # ── Outlier cleaning ──────────────────────────────────────────────────────
    logger.info("Cleaning sale dataset …")
    sale_df, sale_outlier_stats = clean_training_data(
        sale_df, price_col="price",
        iqr_lower=settings.outlier_iqr_lower, iqr_upper=settings.outlier_iqr_upper,
        if_contamination=settings.outlier_if_contamination,
    )
    logger.info("Cleaning rental dataset …")
    rental_df, rental_outlier_stats = clean_training_data(
        rental_df, price_col="price",
        iqr_lower=settings.outlier_iqr_lower, iqr_upper=settings.outlier_iqr_upper,
        if_contamination=settings.outlier_if_contamination,
    )

    # ── Fit shared encoders on combined vocabulary ────────────────────────────
    all_df = pd.concat([sale_df, rental_df], ignore_index=True)
    le_city     = LabelEncoder()
    le_district = LabelEncoder()
    le_type     = LabelEncoder()
    le_city.fit(all_df["city"].str.strip())
    le_district.fit(all_df["district"].fillna(all_df["city"]).str.strip())
    le_type.fit(all_df["type"].str.strip().str.upper())

    joblib.dump(le_city,     save_dir / "city_encoder.pkl")
    joblib.dump(le_district, save_dir / "district_encoder.pkl")
    joblib.dump(le_type,     save_dir / "type_encoder.pkl")
    joblib.dump({
        "cities":    list(le_city.classes_),
        "districts": list(le_district.classes_),
        "types":     list(le_type.classes_),
    }, save_dir / "known_classes.pkl")
    logger.info(
        f"Encoders — {len(le_city.classes_)} cities, "
        f"{len(le_district.classes_)} districts, {len(le_type.classes_)} types"
    )

    results = {}
    fi_combined = {}

    # ── Sale model ────────────────────────────────────────────────────────────
    logger.info(f"=== SALE MODEL ({len(sale_df)} samples after cleaning) ===")
    X_s, y_s = _prepare(sale_df, le_city, le_district, le_type, fit=False)
    Xs_tr, Xs_te, ys_tr, ys_te = train_test_split(X_s, y_s, test_size=0.15, random_state=42)
    sale_model, sale_mae, sale_r2 = _train_xgb(Xs_tr, ys_tr, Xs_te, ys_te, "SALE")
    joblib.dump(sale_model, save_dir / "price_model_sale.pkl")
    results["sale"] = {
        "mae": round(sale_mae, 2), "r2": round(sale_r2, 4),
        "samples": len(sale_df), "outlier_stats": sale_outlier_stats,
    }
    fi_combined["sale"] = _extract_feature_importance(sale_model)

    # ── Rental model ──────────────────────────────────────────────────────────
    logger.info(f"=== RENTAL MODEL ({len(rental_df)} samples after cleaning) ===")
    X_r, y_r = _prepare(rental_df, le_city, le_district, le_type, fit=False)
    Xr_tr, Xr_te, yr_tr, yr_te = train_test_split(X_r, y_r, test_size=0.15, random_state=42)
    rent_model, rent_mae, rent_r2 = _train_xgb(Xr_tr, yr_tr, Xr_te, yr_te, "RENTAL")
    joblib.dump(rent_model, save_dir / "price_model_rental.pkl")
    results["rental"] = {
        "mae": round(rent_mae, 2), "r2": round(rent_r2, 4),
        "samples": len(rental_df), "outlier_stats": rental_outlier_stats,
    }
    fi_combined["rental"] = _extract_feature_importance(rent_model)

    # ── Register in model registry ────────────────────────────────────────────
    try:
        registry = ModelRegistry(save_dir)
        version  = registry.save(
            sale_metrics={"mae": results["sale"]["mae"],   "r2": results["sale"]["r2"],   "samples": results["sale"]["samples"]},
            rental_metrics={"mae": results["rental"]["mae"], "r2": results["rental"]["r2"], "samples": results["rental"]["samples"]},
            features=FEATURE_COLS,
            model_type="xgboost",
            outlier_stats={"sale": sale_outlier_stats, "rental": rental_outlier_stats},
            feature_importance=fi_combined,
        )
        results["version"] = version
        logger.info(f"Model registered as {version}")
    except Exception as e:
        logger.warning(f"Registry update failed: {e}")

    logger.info(f"All models saved to {save_dir}")
    return results


if __name__ == "__main__":
    results = train()
    print(f"\n{'='*65}")
    for kind in ("sale", "rental"):
        m = results[kind]
        print(f"{kind.upper():8s}   MAE={m['mae']:>10,.0f} | R2={m['r2']:.4f} | samples={m['samples']}")
    print(f"Version: {results.get('version', 'unknown')}")
    print(f"{'='*65}")
