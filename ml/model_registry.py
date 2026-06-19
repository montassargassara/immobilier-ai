"""
Model Registry — tracks trained model versions and their performance metrics.

Stored as JSON at ml/models/model_registry.json.
Each retrain adds a record; the most recent is the "current" model.

Schema:
{
  "current_version": "v3",
  "models": [
    {
      "version": "v3",
      "trained_at": "2025-06-04T14:00:00",
      "model_type": "xgboost",
      "sale":   {"mae": 95000, "r2": 0.943, "samples": 2000},
      "rental": {"mae": 430,   "r2": 0.961, "samples": 1500},
      "features": ["city_enc", ...],
      "outlier_stats": {...}
    }, ...
  ]
}
"""
import json
import logging
from datetime import datetime
from pathlib import Path

logger = logging.getLogger(__name__)

REGISTRY_FILENAME = "model_registry.json"


class ModelRegistry:
    def __init__(self, models_dir: Path):
        self._path = models_dir / REGISTRY_FILENAME
        models_dir.mkdir(parents=True, exist_ok=True)

    # ── Write ─────────────────────────────────────────────────────────────────

    def save(
        self,
        sale_metrics: dict,
        rental_metrics: dict,
        features: list[str],
        model_type: str = "xgboost",
        outlier_stats: dict | None = None,
        feature_importance: dict | None = None,
    ) -> str:
        """Register a new model version. Returns the version string."""
        registry = self._load()
        current_version = self._next_version(registry)

        record = {
            "version":       current_version,
            "trained_at":    datetime.now().isoformat(timespec="seconds"),
            "model_type":    model_type,
            "sale":          sale_metrics,
            "rental":        rental_metrics,
            "features":      features,
            "outlier_stats": outlier_stats or {},
            "feature_importance": feature_importance or {},
        }

        registry["current_version"] = current_version
        registry.setdefault("models", []).append(record)

        # Keep only last 10 versions
        registry["models"] = registry["models"][-10:]
        self._save(registry)
        logger.info(f"Model Registry: saved version {current_version}")
        return current_version

    # ── Read ──────────────────────────────────────────────────────────────────

    def get_current(self) -> dict | None:
        registry = self._load()
        models = registry.get("models", [])
        return models[-1] if models else None

    def get_history(self) -> list[dict]:
        return self._load().get("models", [])

    def current_version(self) -> str:
        return self._load().get("current_version", "unknown")

    # ── Internals ─────────────────────────────────────────────────────────────

    def _load(self) -> dict:
        if self._path.exists():
            try:
                return json.loads(self._path.read_text(encoding="utf-8"))
            except Exception as e:
                logger.warning(f"Registry read error: {e} — starting fresh")
        return {"current_version": "v0", "models": []}

    def _save(self, data: dict) -> None:
        self._path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

    @staticmethod
    def _next_version(registry: dict) -> str:
        n = len(registry.get("models", []))
        return f"v{n + 1}"
