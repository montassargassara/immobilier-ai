from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.routers import health, price, recommendations, retrain, monitoring
from app.services.price_service import PriceService
from app.services.recommendation_service import RecommendationService


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.price_service = PriceService()
    app.state.price_service.initialize()

    app.state.rec_service = RecommendationService()
    app.state.rec_service.initialize()

    yield


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description=(
        "Production-grade real estate valuation engine for Maison3D Immobilier — "
        "XGBoost + structured comparable retrieval + district market calibration."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:4200", "http://localhost:8080"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health.router,       prefix="/health",  tags=["Health"])
app.include_router(price.router,        prefix="/api/ai",  tags=["Price Estimation"])
app.include_router(recommendations.router, prefix="/api/ai", tags=["Recommendations"])
app.include_router(retrain.router,      prefix="/api/ai",  tags=["Model Management"])
app.include_router(monitoring.router,   prefix="/api/ai",  tags=["Monitoring"])
