# Deployment

The platform deploys as two units: the **FastAPI backend** (Docker) and the **Next.js
frontend** (Vercel). The frontend degrades gracefully — if the API is unreachable it serves
the bundled artifact snapshots, so you can deploy the frontend alone as a static demo.

## 1. Backend → Render (or Railway / any Docker host)

A `render.yaml` blueprint is included. One manual step: the model artifacts
(`backend/artifacts/`, ~25 MB) are build outputs, not repo contents. Two options:

- **Bake at build time (simplest):** uncomment the pipeline line in `backend/Dockerfile`'s
  build (runs `build_dataset.py + train_models.py + run_simulation.py`, ~6 min build), or
- **Attach a persistent disk** at `/app/artifacts` and upload artifacts once via
  `render disk` / `railway volume`.

```bash
# Render
render blueprint launch        # uses render.yaml

# Railway
railway init && railway up     # picks up backend/Dockerfile

# plain Docker
docker build -t wc26-api backend/
docker run -p 8000:8000 -v $PWD/backend/artifacts:/app/artifacts wc26-api
```

Environment variables:

| Var | Default | Purpose |
|---|---|---|
| `CORS_ORIGINS` | `*` | comma-separated allowed origins (set to your Vercel URL) |
| `JSON_LOGS` | `1` in Docker | structured logs |
| `WORLDCUP_ARTIFACTS` | `/app/artifacts` | artifact directory override |
| `MLFLOW_TRACKING_URI` | sqlite local | point at the MLflow service in compose |

## 2. Frontend → Vercel

```bash
cd frontend
vercel deploy --prod
```

Set one environment variable in the Vercel project:

| Var | Value |
|---|---|
| `NEXT_PUBLIC_API_URL` | `https://<your-backend>.onrender.com` |

No other configuration needed — `npm run build` is fully static-safe (the artifact
snapshots under `frontend/public/data/` serve as fallback data).

## 3. Full observability stack (self-hosted)

```bash
make compose-up
```

| Service | Port | Notes |
|---|---|---|
| API | 8000 | health at `/health`, metrics at `/metrics` |
| MLflow | 5001 | Postgres-backed registry, artifact volume |
| Postgres | — | MLflow backend store |
| Prometheus | 9090 | scrapes the API every 15s |
| Grafana | 3001 | provisioned dashboard "World Cup API — Overview" (anonymous read) |

## 4. CI/CD

`.github/workflows/ci.yml` runs on every push/PR:

1. **backend** — ruff + 37 unit tests (synthetic data; no downloads needed)
2. **frontend** — eslint + production build
3. **docker** — buildx image build with GitHub Actions cache

Integration tests (`pytest -m integration`) need trained artifacts and run locally.

## 5. Refreshing models

Match data updates daily upstream. To retrain and refresh everything:

```bash
make pipeline           # re-download → retrain → re-simulate
cd frontend && for f in metrics calibration shap_summary embeddings graph influence \
  bayesian_updates bayesian_posteriors simulation_latest; do
  cp ../backend/artifacts/$f.json public/data/; done   # refresh static fallback
```

Each run is tracked in MLflow (`make mlflow-ui`) and the ensemble version is bumped in the
model registry.
