import SwiftUI

struct ModelsView: View {
    @State private var metrics: MetricsArtifact?
    @State private var calibration: CalibrationArtifact?
    @State private var shap: ShapArtifact?
    @State private var offline = false
    @State private var selectedTeam = "__global__"
    private let api = APIClient()
    private let order = ["elo", "logreg", "rf", "xgb", "lgbm", "catboost", "bayesian", "gnn_gcn", "gnn_sage", "gnn_gat", "ensemble"]

    var body: some View {
        Group {
            if let metrics, let calibration, let shap {
                content(metrics: metrics, calibration: calibration, shap: shap)
            } else {
                LoadingView()
            }
        }
        .navigationTitle("Models")
        .task { await load() }
    }

    private func content(metrics: MetricsArtifact, calibration: CalibrationArtifact, shap: ShapArtifact) -> some View {
        let importance: [(String, Double)] = {
            if selectedTeam != "__global__", let teamRows = shap.teamImportance[selectedTeam] {
                return teamRows.map { ($0.feature, $0.importance) }
            }
            return zip(shap.features, shap.overall).map { ($0, $1) }.sorted { $0.1 > $1.1 }.prefix(12).map { $0 }
        }()
        let maxImportance = importance.map(\.1).max() ?? 1
        let bestAccuracy = metrics.models.values.map(\.accuracy).max() ?? 0
        let bestLogLoss = metrics.models.values.map(\.logLoss).min() ?? 0
        let leaderboardRows = order.compactMap { name -> ModelRow? in
            guard let metric = metrics.models[name] else { return nil }
            return ModelRow(name: name, metric: metric)
        }

        return Screen {
            VStack(alignment: .leading, spacing: 14) {
                OfflineBanner(show: offline)
                HeaderView(
                    title: "Model bench",
                    subtitle: "Every model is scored on the same untouched temporal holdout from \(metrics.splits.testStart) to \(metrics.splits.dataThrough), with proper scoring rules only."
                )

                Panel("Holdout Leaderboard") {
                    VStack(spacing: 8) {
                        HStack {
                            Text("model").frame(maxWidth: .infinity, alignment: .leading)
                            Text("acc").frame(width: 50, alignment: .trailing)
                            Text("loss").frame(width: 58, alignment: .trailing)
                            Text("brier").frame(width: 58, alignment: .trailing)
                        }
                        .font(.system(size: 10, design: .monospaced))
                        .foregroundStyle(Color.dim)

                        ForEach(leaderboardRows) { row in
                            HStack {
                                Text(row.name == "ensemble" ? "stacking ensemble" : row.name)
                                    .font(.caption)
                                    .foregroundStyle(row.name == "ensemble" ? Color.accentGreen : Color.ink)
                                    .frame(maxWidth: .infinity, alignment: .leading)
                                MetricCell(text: pct(row.metric.accuracy, digits: 2), highlighted: row.metric.accuracy == bestAccuracy)
                                    .frame(width: 50)
                                MetricCell(text: String(format: "%.4f", row.metric.logLoss), highlighted: row.metric.logLoss == bestLogLoss)
                                    .frame(width: 58)
                                MetricCell(text: String(format: "%.4f", row.metric.brier))
                                    .frame(width: 58)
                            }
                        }
                    }
                }

                Panel("Stacking Weights") {
                    VStack(spacing: 9) {
                        ForEach(metrics.stackingWeights.sorted { $0.value > $1.value }, id: \.key) { key, value in
                            BarRow(label: key, value: value, maxValue: 0.35, detail: pct(value), color: .accentCyan)
                        }
                    }
                    Text("Best GNN by validation: \(metrics.bestGnnArch.uppercased())")
                        .font(.caption)
                        .foregroundStyle(Color.dim)
                }

                Panel("Reliability") {
                    CalibrationLines(calibration: calibration)
                        .frame(height: 220)
                }

                Panel("Feature Importance") {
                    Picker("Team", selection: $selectedTeam) {
                        Text("global").tag("__global__")
                        ForEach(shap.teamImportance.keys.sorted(), id: \.self) { Text($0).tag($0) }
                    }
                    .pickerStyle(.menu)
                    VStack(spacing: 9) {
                        ForEach(importance, id: \.0) { feature, value in
                            BarRow(label: feature, value: value, maxValue: maxImportance, detail: String(format: "%.3f", value), color: .gold)
                        }
                    }
                }
            }
        }
    }

    private func load() async {
        do {
            async let m: LoadResult<MetricsArtifact> = api.get("/api/models/metrics", fallback: "metrics.json")
            async let c: LoadResult<CalibrationArtifact> = api.get("/api/models/calibration", fallback: "calibration.json")
            async let s: LoadResult<ShapArtifact> = api.get("/api/shap/global", fallback: "shap_summary.json")
            let (metricsResult, calibrationResult, shapResult) = try await (m, c, s)
            metrics = metricsResult.value
            calibration = calibrationResult.value
            shap = shapResult.value
            offline = metricsResult.offline || calibrationResult.offline || shapResult.offline
        } catch {
            print(error.localizedDescription)
        }
    }
}

private struct ModelRow: Identifiable {
    var id: String { name }
    let name: String
    let metric: ModelMetric
}

struct CalibrationLines: View {
    let calibration: CalibrationArtifact
    private let names = ["elo", "xgb", "bayesian", "ensemble"]
    private let colors: [Color] = [.dim, .gold, .accentCyan, .accentGreen]

    var body: some View {
        GeometryReader { proxy in
            ZStack {
                Path { path in
                    path.move(to: CGPoint(x: 0, y: proxy.size.height))
                    path.addLine(to: CGPoint(x: proxy.size.width, y: 0))
                }
                .stroke(Color.line, style: StrokeStyle(lineWidth: 1, dash: [4, 4]))

                ForEach(Array(names.enumerated()), id: \.element) { index, name in
                    if let points = calibration[name]?["home_win"], !points.isEmpty {
                        Path { path in
                            for (offset, point) in points.enumerated() {
                                let x = proxy.size.width * point.predicted
                                let y = proxy.size.height * (1 - point.observed)
                                offset == 0 ? path.move(to: CGPoint(x: x, y: y)) : path.addLine(to: CGPoint(x: x, y: y))
                            }
                        }
                        .stroke(colors[index], lineWidth: 2)
                    }
                }
            }
        }
    }
}
