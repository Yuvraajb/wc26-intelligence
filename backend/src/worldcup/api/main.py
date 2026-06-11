"""FastAPI application: every platform capability behind a REST endpoint."""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from worldcup import __version__
from worldcup.api.monitoring import setup_monitoring
from worldcup.api.routers import insights, predict, simulation, teams
from worldcup.api.store import get_store
from worldcup.logging_conf import setup_logging

log = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    setup_logging(json_logs=os.environ.get("JSON_LOGS", "0") == "1")
    get_store()  # fail fast if the bundle is missing
    yield


app = FastAPI(
    title="World Cup Intelligence API",
    description="ML, Bayesian, and graph-based international football prediction platform",
    version=__version__,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=os.environ.get("CORS_ORIGINS", "*").split(","),
    allow_methods=["*"],
    allow_headers=["*"],
)
setup_monitoring(app)

app.include_router(teams.router)
app.include_router(predict.router)
app.include_router(simulation.router)
app.include_router(insights.router)


@app.get("/health")
def health():
    store = get_store()
    return {
        "status": "ok",
        "version": __version__,
        "bundle_trained_at": store.bundle.trained_at,
        "data_as_of": str(store.bundle.feature_builder.as_of),
        "artifacts": sorted(store.artifacts.keys()),
    }
