"""Pydantic request/response schemas for the public API."""

from __future__ import annotations

from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    home_team: str = Field(..., examples=["Argentina"])
    away_team: str = Field(..., examples=["France"])
    neutral: bool = True
    importance: str = Field("world_cup", description="friendly|minor|wc_qualifier|continental|world_cup")


class SimulateRequest(BaseModel):
    n_sims: int = Field(5000, ge=100, le=50_000)
    seed: int = 7


class TeamSummary(BaseModel):
    team: str
    elo: float
    rank: int
    matches: int
    form_pts5: float | None = None
    attack: float | None = None
    defense: float | None = None
    attack_sd: float | None = None
    defense_sd: float | None = None
