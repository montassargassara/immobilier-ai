"""
Outlier detection for real estate price data.

Two complementary methods:
  1. IQR  — removes statistically extreme prices (fast, interpretable)
  2. Isolation Forest — removes multivariate anomalies (fake/erroneous listings)

Applied during training data preparation and comparable price retrieval.
"""
import logging
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ── IQR-based outlier removal ─────────────────────────────────────────────────

def remove_iqr_outliers(
    prices: np.ndarray | list,
    lower_q: float = 0.05,
    upper_q: float = 0.95,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Remove prices outside [lower_q, upper_q] quantile range.

    Returns:
        (clean_prices, boolean_mask)  — mask[i]=True means kept.
    """
    arr = np.asarray(prices, dtype=float)
    if len(arr) < 4:
        return arr, np.ones(len(arr), dtype=bool)
    lo = np.quantile(arr, lower_q)
    hi = np.quantile(arr, upper_q)
    mask = (arr >= lo) & (arr <= hi)
    removed = int((~mask).sum())
    if removed:
        logger.debug(f"IQR removed {removed}/{len(arr)} outliers (q{lower_q*100:.0f}={lo:,.0f}, q{upper_q*100:.0f}={hi:,.0f})")
    return arr[mask], mask


# ── Isolation Forest ──────────────────────────────────────────────────────────

def remove_isolation_forest(
    df: pd.DataFrame,
    feature_cols: list[str],
    price_col: str = "price",
    contamination: float = 0.04,
) -> tuple[pd.DataFrame, int]:
    """
    Detect multivariate anomalies using Isolation Forest.
    Works on a combination of feature_cols (size, price, etc.).

    Returns:
        (clean_df, n_removed)
    """
    if len(df) < 30:
        return df, 0
    try:
        from sklearn.ensemble import IsolationForest
        from sklearn.preprocessing import RobustScaler

        cols = [c for c in feature_cols if c in df.columns]
        if price_col in df.columns:
            cols = cols + [price_col]
        if not cols:
            return df, 0

        X = df[cols].fillna(0).values
        X = RobustScaler().fit_transform(X)

        clf = IsolationForest(contamination=contamination, random_state=42, n_jobs=-1)
        preds = clf.fit_predict(X)
        mask = preds == 1
        n_removed = int((~mask).sum())
        if n_removed:
            logger.info(f"IsolationForest removed {n_removed}/{len(df)} anomalies")
        return df[mask].reset_index(drop=True), n_removed
    except Exception as e:
        logger.warning(f"IsolationForest failed: {e} — skipping outlier removal")
        return df, 0


# ── Combined pipeline ─────────────────────────────────────────────────────────

def clean_training_data(
    df: pd.DataFrame,
    price_col: str = "price",
    iqr_lower: float = 0.03,
    iqr_upper: float = 0.97,
    if_contamination: float = 0.04,
) -> tuple[pd.DataFrame, dict]:
    """
    Full outlier cleaning pipeline for a training dataset.
    Steps:
      1. Drop rows with missing/non-positive prices
      2. IQR filter on raw price (removes clear errors)
      3. Isolation Forest on multivariate features (removes subtle anomalies)

    Returns:
        (clean_df, stats_dict)
    """
    n_start = len(df)
    stats: dict = {"n_start": n_start}

    # Step 1: basic sanity
    df = df[df[price_col].notna() & (df[price_col] > 0)].copy()
    stats["n_after_nan"] = len(df)

    # Step 2: IQR on price
    _, mask = remove_iqr_outliers(df[price_col].values, lower_q=iqr_lower, upper_q=iqr_upper)
    df = df[mask].reset_index(drop=True)
    stats["n_after_iqr"] = len(df)

    # Step 3: Isolation Forest
    iso_cols = ["surface", "bedrooms", "bathrooms", "etage"]
    df, n_if = remove_isolation_forest(df, iso_cols, price_col=price_col, contamination=if_contamination)
    stats["n_after_isolation_forest"] = len(df)
    stats["n_removed_total"] = n_start - len(df)
    stats["removal_pct"] = round(stats["n_removed_total"] / max(n_start, 1) * 100, 1)

    logger.info(
        f"Outlier cleaning: {n_start} -> {len(df)} rows "
        f"(removed {stats['n_removed_total']}, {stats['removal_pct']}%)"
    )
    return df, stats
