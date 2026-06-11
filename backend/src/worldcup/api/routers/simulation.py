"""Tournament simulation: cached artifact + on-demand re-simulation."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from worldcup.api.monitoring import SIMULATIONS
from worldcup.api.schemas import SimulateRequest
from worldcup.api.store import get_store

router = APIRouter(prefix="/api/simulation", tags=["simulation"])


@router.get("/latest")
def latest():
    store = get_store()
    if "simulation_latest" not in store.artifacts:
        raise HTTPException(404, "no simulation artifact; run scripts/run_simulation.py")
    return store.artifacts["simulation_latest"]


@router.post("/run")
def run(req: SimulateRequest):
    store = get_store()
    result = store.simulator.run(n_sims=req.n_sims, seed=req.seed)
    SIMULATIONS.inc()
    return result
