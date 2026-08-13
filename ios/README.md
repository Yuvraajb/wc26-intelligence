# WC26 Intelligence iOS

Native SwiftUI companion app for the existing WC26 Intelligence platform.

## What it uses

- Same FastAPI backend contract as the Next.js frontend:
  - `GET /api/simulation/latest`
  - `POST /api/simulation/run`
  - `GET /api/teams`
  - `POST /api/predict`
  - model, SHAP, graph, embedding, influence, and Bayesian endpoints
- Same static artifact snapshots bundled into the app from `frontend/public/data`.
- Live backend first, bundled JSON fallback for read-only dashboards.

## Run

1. Start the backend if you want live prediction and re-simulation:

   ```bash
   make api
   ```

2. Open `ios/WC26Intelligence.xcodeproj` in Xcode, or build with:

   ```bash
   xcodebuild \
     -project ios/WC26Intelligence.xcodeproj \
     -scheme WC26Intelligence \
     -configuration Debug \
     -destination 'platform=iOS Simulator,name=iPhone 16' \
     -derivedDataPath ios/DerivedData
   ```

The simulator can reach the local backend at `http://localhost:8000`. On a physical device,
change `APIClient.baseURL` to your machine's LAN address.
