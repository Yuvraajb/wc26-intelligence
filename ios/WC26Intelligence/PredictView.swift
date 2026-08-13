import SwiftUI

struct PredictView: View {
    @State private var teams: [TeamRanking] = []
    @State private var home = "Argentina"
    @State private var away = "France"
    @State private var neutral = true
    @State private var prediction: Prediction?
    @State private var offline = false
    @State private var loading = false
    @State private var error: String?
    private let api = APIClient()

    var body: some View {
        Screen {
            VStack(alignment: .leading, spacing: 14) {
                OfflineBanner(show: offline)
                HeaderView(
                    title: "Match predictor",
                    subtitle: "Five models vote; the stacking meta-learner combines them. Bayesian credible intervals quantify how sure the system is allowed to be."
                )

                Panel {
                    VStack(spacing: 12) {
                        Picker("Home", selection: $home) {
                            ForEach(teams) { Text("\($0.team) (\(Int($0.elo)))").tag($0.team) }
                        }
                        Picker("Away", selection: $away) {
                            ForEach(teams) { Text("\($0.team) (\(Int($0.elo)))").tag($0.team) }
                        }
                        Toggle("Neutral venue", isOn: $neutral)
                        Button {
                            Task { await predict() }
                        } label: {
                            Label(loading ? "Computing" : "Predict", systemImage: "scope")
                                .frame(maxWidth: .infinity)
                        }
                        .buttonStyle(.borderedProminent)
                        .tint(.accentGreen)
                        .disabled(loading || offline || home == away)
                    }
                }

                if offline {
                    Text("Predictions require the live backend.")
                        .font(.caption)
                        .foregroundStyle(Color.gold)
                }
                if let error {
                    Text(error).font(.caption).foregroundStyle(Color.loss)
                }

                if let prediction {
                    predictionContent(prediction)
                }
            }
        }
        .navigationTitle("Predict")
        .task { await loadTeams() }
    }

    private func predictionContent(_ prediction: Prediction) -> some View {
        let modelNames = ["xgb": "XGBoost", "lgbm": "LightGBM", "catboost": "CatBoost", "bayesian": "Bayesian", "gnn": "Graph NN"]
        let topShap = prediction.shap
            .sorted { abs($0.shap["home_win"] ?? 0) > abs($1.shap["home_win"] ?? 0) }
            .prefix(10)
        let maxShap = topShap.map { abs($0.shap["home_win"] ?? 0) }.max() ?? 1
        let maxGrid = prediction.scoreGrid.flatMap(\.self).max() ?? 1

        return VStack(alignment: .leading, spacing: 14) {
            Panel("Ensemble Verdict") {
                ProbabilityBar(
                    probs: prediction.ensemble,
                    labels: ["\(prediction.homeTeam) win", "Draw", "\(prediction.awayTeam) win"]
                )
                Text("Expected goals \(prediction.bayesianCi.expectedGoals.first ?? 0, specifier: "%.2f") - \(prediction.bayesianCi.expectedGoals.dropFirst().first ?? 0, specifier: "%.2f")")
                    .font(.system(size: 12, design: .monospaced))
                    .foregroundStyle(Color.dim)
            }

            Panel("Model Committee") {
                VStack(spacing: 9) {
                    ForEach(prediction.perModel.keys.sorted(), id: \.self) { name in
                        if let probs = prediction.perModel[name] {
                            HStack {
                                Text(modelNames[name] ?? name).font(.caption).foregroundStyle(Color.ink)
                                Spacer()
                                ForEach(probs.indices, id: \.self) { index in
                                    Text(pct(probs[index]))
                                        .font(.system(size: 12, design: .monospaced))
                                        .foregroundStyle(Color.dim)
                                        .frame(width: 52, alignment: .trailing)
                                }
                            }
                        }
                    }
                    Divider().overlay(Color.line)
                    HStack {
                        Text("Bayesian 95% CI").font(.caption).foregroundStyle(Color.dim)
                        Spacer()
                        ForEach(prediction.bayesianCi.ciLow.indices, id: \.self) { index in
                            Text("\(pct(prediction.bayesianCi.ciLow[index], digits: 0))-\(pct(prediction.bayesianCi.ciHigh[index], digits: 0))")
                                .font(.system(size: 11, design: .monospaced))
                                .foregroundStyle(Color.dim)
                                .frame(width: 62, alignment: .trailing)
                        }
                    }
                }
            }

            Panel("Scoreline Heatmap") {
                Grid(horizontalSpacing: 4, verticalSpacing: 4) {
                    ForEach(prediction.scoreGrid.indices, id: \.self) { row in
                        GridRow {
                            ForEach(prediction.scoreGrid[row].indices, id: \.self) { column in
                                let p = prediction.scoreGrid[row][column]
                                Text(p > 0.005 ? String(format: "%.0f", p * 100) : "")
                                    .font(.system(size: 9, design: .monospaced))
                                    .foregroundStyle(p / maxGrid > 0.5 ? Color.appBackground : Color.dim)
                                    .frame(width: 32, height: 32)
                                    .background(Color.accentCyan.opacity(max(0.08, 0.95 * p / maxGrid)))
                                    .clipShape(RoundedRectangle(cornerRadius: 4))
                            }
                        }
                    }
                }
            }

            Panel("SHAP Attribution") {
                VStack(spacing: 9) {
                    ForEach(Array(topShap)) { contribution in
                        let value = contribution.shap["home_win"] ?? 0
                        BarRow(
                            label: contribution.feature,
                            value: abs(value),
                            maxValue: maxShap,
                            detail: String(format: "%+.3f", value),
                            color: value >= 0 ? .accentGreen : .loss
                        )
                    }
                }
            }
        }
    }

    private func loadTeams() async {
        do {
            let result: LoadResult<TeamEnvelope> = try await api.get("/api/teams?limit=250", fallback: "teams.json")
            teams = result.value.teams
            offline = result.offline
        } catch {
            self.error = error.localizedDescription
        }
    }

    private func predict() async {
        loading = true
        defer { loading = false }
        do {
            prediction = try await api.post(
                "/api/predict",
                body: PredictRequest(homeTeam: home, awayTeam: away, neutral: neutral, importance: "world_cup")
            )
            error = nil
        } catch {
            self.error = error.localizedDescription
        }
    }
}
