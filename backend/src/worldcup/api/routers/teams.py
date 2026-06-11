"""Team rankings and per-team detail."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from worldcup.api.store import get_store

router = APIRouter(prefix="/api/teams", tags=["teams"])


@router.get("")
def list_teams(limit: int = 250):
    store = get_store()
    rankings = store.bundle.feature_builder.rankings().head(limit)
    posteriors = {p["team"]: p for p in store.artifacts.get("bayesian_posteriors", [])}
    out = []
    for rank, row in enumerate(rankings.itertuples(index=False), start=1):
        post = posteriors.get(row.team, {})
        out.append(
            {
                "team": row.team,
                "rank": rank,
                "elo": round(row.elo, 1),
                "matches": row.matches,
                "form_pts5": row.form_pts5,
                "last_match": row.last_match,
                "attack": post.get("attack"),
                "defense": post.get("defense"),
                "attack_sd": post.get("attack_sd"),
                "defense_sd": post.get("defense_sd"),
            }
        )
    return {"teams": out, "as_of": str(store.bundle.feature_builder.as_of)}


@router.get("/{team}")
def team_detail(team: str):
    store = get_store()
    builder = store.bundle.feature_builder
    if team not in builder.teams:
        raise HTTPException(404, f"unknown team '{team}'")
    ts = builder.teams[team]
    sim = next(
        (t for t in store.artifacts.get("simulation_latest", {}).get("teams", []) if t["team"] == team),
        None,
    )
    influence = store.artifacts.get("influence", {}).get(team, [])
    return {
        "team": team,
        "elo": round(ts.elo, 1),
        "matches": ts.matches,
        "last_match": str(ts.last_date.date()) if ts.last_date is not None else None,
        "recent": [{"points": p, "gf": gf, "ga": ga} for p, gf, ga in ts.recent],
        "bayesian": store.bundle.bayesian.posterior_summary(team),
        "world_cup": sim,
        "gat_influences": influence,
    }
