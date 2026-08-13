# WC26 Intelligence — World Cup Prediction Platform

A hobby project: an end-to-end machine learning platform that predicts international
football matches and simulates the 2026 FIFA World Cup, built around three complementary
modeling families — gradient boosting, Bayesian inference, and graph neural networks —
combined by a stacking meta-learner and propagated through a vectorized Monte Carlo
tournament engine.

![CI](https://github.com/Yuvraajb/wc26-intelligence/actions/workflows/ci.yml/badge.svg)

> **It called it.** Trained only on matches through 2026-06-10, before the tournament
> kicked off, the simulation's single most likely final — out of every possible pairing
> across 20,000 Monte Carlo draws — was **Spain vs. Argentina (9.6% of draws)**, with
> **Spain as the top champion pick at 25.4%**. That's exactly the final that was played,
> and exactly who won it. See [Headline results](#headline-results) for the full
> probability breakdown — the model never claimed certainty, just correctly rated it the
> best bet in a 48-team field.

## Headline results

Every model is evaluated on the same untouched temporal holdout: **3,576 international
matches from 2023-01-01 through 2026-06-10** (training data ends where the holdout begins —
no shuffled cross-validation anywhere).

| Model | Accuracy | Log loss ↓ | Brier ↓ | ECE ↓ |
|---|---|---|---|---|
| Elo baseline | .606 | .8765 | .5150 | .0445 |
| Logistic regression | .608 | .8555 | .5030 | .0202 |
| Random forest | .605 | .8613 | .5060 | .0225 |
| XGBoost (Optuna-tuned) | .609 | .8594 | .5049 | .0123 |
| LightGBM (Optuna-tuned) | **.611** | .8585 | .5045 | .0124 |
| CatBoost | .607 | .8599 | .5056 | .0210 |
| Bayesian Poisson (Laplace) | .597 | .8850 | .5195 | .0389 |
| GNN — GCN / SAGE / GAT (from scratch) | .601–.605 | .865–.882 | .510–.519 | — |
| **Stacking ensemble** | .610 | .8585 | **.5043** | .0286 |

The interesting finding: the stacking meta-learner assigns its **largest trust weight to the
Bayesian model (0.31)** and the GNN (0.20) despite weaker standalone scores — they carry
signal the correlated tree ensembles don't have.

Current simulation (20,000 tournaments + 8 posterior re-draws): **Spain 25.4%**,
Argentina 18.7%, France 9.4% to win the 2026 World Cup — with Monte Carlo *and* epistemic
(parameter) uncertainty quantified separately per team.

## Architecture

```
            ┌────────────────────────  backend (Python 3.12)  ───────────────────────┐
            │                                                                         │
 results.csv│  Stage 1                Stage 2                       Stage 3           │
 (48k intl  │  ┌──────────┐  ┌──────────────────────────┐  ┌──────────────────────┐   │
  matches)──┼─▶│ download  │─▶│ LogReg · RF · XGB · LGBM │─▶│ 48-team Monte Carlo  │   │
            │  │ clean     │  │ CatBoost (Optuna)        │  │ official 2026 bracket│   │
            │  │ Elo/form  │  │ Bayesian Poisson (MAP +  │  │ third-place alloc    │   │
            │  │ features  │  │   Laplace + Dixon-Coles) │  │ ET/penalty model     │   │
            │  │ validate  │  │ GCN/SAGE/GAT (scratch)   │  │ MC + posterior CIs   │   │
            │  │ manifest  │  │ SHAP · stacking ensemble │  └──────────────────────┘   │
            │  └──────────┘  └──────────────────────────┘                              │
            │        Stage 4: MLflow registry · JSON logging · Prometheus · Docker · CI│
            │        Stage 5: FastAPI — predictions, simulations, SHAP, graph, Bayesian│
            └─────────────────────────────────────┬───────────────────────────────────┘
                                                  │ REST + static artifact fallback
            ┌─────────────────────────────────────▼───────────────────────────────────┐
            │  frontend (Next.js 16 · TS · Tailwind 4 · Framer Motion · Recharts · D3)│
            │  overview · simulator · predictor+SHAP · force-graph · embeddings ·     │
            │  Bayesian lab · model bench                                             │
            └─────────────────────────────────────────────────────────────────────────┘
```

### What makes it more than a Kaggle notebook

- **Leakage-free by construction** — a single stateful `FeatureBuilder` replays history
  chronologically and emits each match's features *before* folding in its result; the same
  object featurizes hypothetical matchups at inference time.
- **Hand-rolled Bayesian inference** — weighted Poisson attack/defense model with analytic
  gradients, MAP via L-BFGS, posterior covariance from the exact Fisher information,
  Dixon-Coles low-score correction, sequential posterior updating, and posterior-predictive
  credible intervals. No PPL dependency.
- **GNNs implemented from scratch** in PyTorch (dense adjacency): GCN, GraphSAGE, and
  multi-head GAT with inspectable attention. Graph communities recovered by modularity
  rediscover the continental confederations from topology alone.
- **Honest uncertainty** — the simulator separates Monte Carlo error (batch means) from
  epistemic uncertainty (re-simulating under Bayesian posterior parameter draws).
- **One prediction path** — API, simulator, and frontend all flow through
  `ProductionBundle.predict_batch`, with neutral-venue symmetrization.
- **Real MLOps** — MLflow tracking + model registry, content-addressed data manifest,
  Prometheus/Grafana, JSON logs, GitHub Actions, Docker Compose stack.

## Quick start

```bash
# backend: venv + deps (uses uv; plain pip works too)
make setup

# full pipeline: download data → features → train all models → simulate the World Cup
make pipeline            # ~5 minutes on a laptop

# serve the API (http://localhost:8000/docs)
make api

# frontend (http://localhost:3000)
cd frontend && npm install && NEXT_PUBLIC_API_URL=http://localhost:8000 npm run dev

# iOS companion app (needs the API running for live data)
open ios/WC26Intelligence.xcodeproj

# tests + lint
make test && make lint

# the whole production stack: API + Postgres + MLflow + Prometheus + Grafana
make compose-up          # grafana at :3001, mlflow at :5001, prometheus at :9090
```

macOS note: LightGBM needs an OpenMP runtime. If import fails, link one that ships with
torch: `ln -sf $(pwd)/backend/.venv/lib/python3.12/site-packages/torch/lib/libomp.dylib`
into `/opt/homebrew/opt/libomp/lib/` (the Docker image handles this with `libgomp1`).

## API surface (FastAPI, `/docs` for OpenAPI)

| Endpoint | What it serves |
|---|---|
| `POST /api/predict` | per-model + ensemble probs, Bayesian CIs, score grid, SHAP attribution |
| `GET/POST /api/simulation/latest · /run` | cached / on-demand Monte Carlo tournament |
| `GET /api/teams · /api/teams/{name}` | Elo rankings, form, posterior, GAT influences |
| `GET /api/models/metrics · /calibration` | holdout leaderboard, reliability curves |
| `GET /api/shap/global` | global + team-specific importance, dependence data |
| `GET /api/graph · /api/embeddings · /api/influence` | match graph, 2D projections, attention |
| `GET /api/bayesian/posteriors · /updates` | team posteriors, sequential-updating story |
| `GET /health · /metrics` | health probe, Prometheus exposition |

## Data

[martj42/international_results](https://github.com/martj42/international_results) (CC0):
every men's full international since 1872. The pipeline records SHA-256 hashes, row counts,
and timestamps for every produced dataset in `backend/data/manifest.json`.

## Repository layout

```
backend/
  src/worldcup/
    data/        download · clean · features (Elo/form/h2h) · validate · versioning
    models/      baselines · trees+Optuna · bayesian (MAP/Laplace/DC) · evaluation
    gnn/         graph build · GCN/SAGE/GAT layers · training · attention export
    ensemble/    stacking meta-model
    simulation/  Monte Carlo engine · third-place allocation
    api/         FastAPI app · routers · Prometheus monitoring
    mlops/       MLflow tracking + registry
  scripts/       build_dataset.py · train_models.py · run_simulation.py
  tests/         37 unit tests + 9 API integration tests
  configs/       worldcup_2026.json (official draw + bracket)
frontend/        Next.js app (7 dashboards)
ios/             SwiftUI companion app (WC26Intelligence), same API contract
infra/           prometheus + grafana provisioning
docker-compose.yml · Makefile · .github/workflows/ci.yml
```

See [DEPLOYMENT.md](DEPLOYMENT.md) for cloud deployment (Vercel + Render/Railway + Docker).

## Modeling notes & honest limitations

- Group tiebreakers implement points → goal diff → goals for → drawing of lots; the full
  FIFA head-to-head cascade is approximated (documented in `simulation/engine.py`).
- GNN node features are frozen at the train-window boundary (standard static-graph
  simplification; pair features stay fully temporal).
- Independent-Poisson scorelines underestimate draws slightly; the Dixon-Coles ρ correction
  recovers most of it, and W/D/L probabilities come from the calibrated ensemble, not raw
  Poisson.
- Penalty shootouts use a damped Elo edge — shootouts are mostly, but not entirely, coin flips.
