PY := backend/.venv/bin/python

.PHONY: setup data train simulate pipeline api test lint frontend compose-up compose-down mlflow-ui

setup:            ## create venv + install backend deps
	cd backend && uv venv --python 3.12 .venv && uv pip install -p .venv/bin/python -e ".[dev]"

data:             ## stage 1: download + clean + features + validate
	cd backend && .venv/bin/python scripts/build_dataset.py

train:            ## stage 2: train every model, export artifacts
	cd backend && .venv/bin/python scripts/train_models.py

simulate:         ## stage 3: monte carlo world cup simulation
	cd backend && .venv/bin/python scripts/run_simulation.py

pipeline: data train simulate  ## full backend pipeline

api:              ## run the FastAPI server locally
	cd backend && .venv/bin/uvicorn worldcup.api.main:app --reload --port 8000

test:             ## backend test suite
	cd backend && .venv/bin/pytest

lint:             ## ruff
	cd backend && .venv/bin/ruff check src tests scripts

frontend:         ## next.js dev server
	cd frontend && npm run dev

compose-up:       ## full stack: api + postgres + mlflow + prometheus + grafana
	docker compose up --build -d

compose-down:
	docker compose down

mlflow-ui:        ## local mlflow UI against sqlite store
	cd backend && .venv/bin/mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
