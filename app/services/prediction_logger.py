"""
Prediction Logger — appends each estimation to a JSONL log file.

Enables:
  - Monitoring prediction volumes and distributions
  - Detecting model drift over time
  - Auditing individual estimations
  - Building a ground-truth dataset when actual transaction prices are known

Log location: ml/models/predictions.jsonl (one JSON object per line).
Rotate when file exceeds MAX_FILE_SIZE_MB.
"""
import json
import logging
import threading
from datetime import datetime
from pathlib import Path

from app.config import settings

logger = logging.getLogger(__name__)

MAX_FILE_SIZE_MB = 50
_lock = threading.Lock()


class PredictionLogger:
    def __init__(self, log_dir: Path | None = None):
        self._log_dir = log_dir or settings.models_dir
        self._log_dir.mkdir(parents=True, exist_ok=True)
        self._log_path = self._log_dir / "predictions.jsonl"

    def log(
        self,
        city: str,
        district: str | None,
        property_type: str,
        surface: float,
        bedrooms: int,
        xgb_price: float | None,
        knn_price: float | None,
        market_index: float,
        final_price: float,
        confidence: int,
        n_comparables: int,
        is_rental: bool,
        model_version: str,
        w_xgb: float,
        w_knn: float,
    ) -> None:
        record = {
            "ts":             datetime.now().isoformat(timespec="seconds"),
            "type":           "rental" if is_rental else "sale",
            "city":           city,
            "district":       district,
            "property_type":  property_type,
            "surface":        surface,
            "bedrooms":       bedrooms,
            "xgb_price":      int(xgb_price) if xgb_price else None,
            "knn_price":      int(knn_price)  if knn_price  else None,
            "market_index":   round(market_index, 4),
            "final_price":    int(final_price),
            "confidence":     confidence,
            "n_comparables":  n_comparables,
            "model_version":  model_version,
            "weights":        {"xgb": round(w_xgb, 3), "knn": round(w_knn, 3)},
        }
        try:
            with _lock:
                self._rotate_if_needed()
                with self._log_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
        except Exception as e:
            logger.warning(f"PredictionLogger: write failed — {e}")

    def get_stats(self) -> dict:
        """Return aggregate statistics from the prediction log."""
        if not self._log_path.exists():
            return {"total": 0, "message": "No predictions logged yet"}
        try:
            records = []
            with self._log_path.open(encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        records.append(json.loads(line))
            if not records:
                return {"total": 0}

            import statistics
            sale_prices   = [r["final_price"] for r in records if r["type"] == "sale"   and r["final_price"]]
            rental_prices = [r["final_price"] for r in records if r["type"] == "rental" and r["final_price"]]
            confs         = [r["confidence"]  for r in records if r.get("confidence")]

            stats: dict = {
                "total":            len(records),
                "sale_predictions": len(sale_prices),
                "rental_predictions": len(rental_prices),
                "avg_confidence":   round(statistics.mean(confs), 1) if confs else None,
                "log_file_kb":      round(self._log_path.stat().st_size / 1024, 1),
            }
            if sale_prices:
                stats["sale_avg_price"]    = int(statistics.mean(sale_prices))
                stats["sale_median_price"] = int(statistics.median(sale_prices))
            if rental_prices:
                stats["rental_avg_price"]    = int(statistics.mean(rental_prices))
                stats["rental_median_price"] = int(statistics.median(rental_prices))

            # City breakdown
            from collections import Counter
            city_counts = Counter(r["city"] for r in records)
            stats["top_cities"] = dict(city_counts.most_common(5))
            return stats
        except Exception as e:
            logger.warning(f"PredictionLogger.get_stats failed: {e}")
            return {"error": str(e)}

    def _rotate_if_needed(self) -> None:
        if not self._log_path.exists():
            return
        size_mb = self._log_path.stat().st_size / (1024 * 1024)
        if size_mb >= MAX_FILE_SIZE_MB:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            archive = self._log_dir / f"predictions_{ts}.jsonl"
            self._log_path.rename(archive)
            logger.info(f"PredictionLogger: rotated to {archive}")
