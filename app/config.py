from pydantic_settings import BaseSettings
from pathlib import Path


class Settings(BaseSettings):
    app_name: str = "Maison3D AI Service"
    app_version: str = "3.0.0"
    host: str = "0.0.0.0"
    port: int = 8000

    db_host: str = "localhost"
    db_port: int = 3306
    db_name: str = "immobilierdttb"
    db_user: str = "root"
    db_password: str = ""

    models_dir: Path = Path(__file__).parent.parent / "ml" / "models"
    min_training_samples: int = 50

    # Hybrid model default weights — overridden dynamically at runtime
    xgb_weight: float = 0.60
    knn_weight: float = 0.40

    # KNN comparable engine
    knn_neighbors: int = 15
    knn_max_distance_km: float = 12.0
    knn_price_tolerance: float = 0.40   # ±40 % of xgb price for comparable filtering

    # Auto-retrain trigger
    retrain_threshold: int = 50

    # Market calibration
    calibration_enabled: bool = True
    time_adjustment_enabled: bool = True

    # Outlier detection during training
    outlier_iqr_lower: float = 0.03
    outlier_iqr_upper: float = 0.97
    outlier_if_contamination: float = 0.04

    class Config:
        env_file = ".env"


settings = Settings()
