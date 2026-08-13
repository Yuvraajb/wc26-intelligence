import SwiftUI

struct OverviewView: View {
    @State private var simulation: Simulation?
    @State private var metrics: MetricsArtifact?
    @State private var offline = false
    @State private var error: String?
    private let api = APIClient()

    var body: some View {
        Group {
            if let simulation, let metrics {
                content(simulation: simulation, metrics: metrics)
            } else if let error {
                Screen { Text(error).foregroundStyle(Color.loss) }
            } else {
                LoadingView()
            }
        }
        .navigationTitle("WC26 Intelligence")
        .task { await load() }
    }

    private func content(simulation: Simulation, metrics: MetricsArtifact) -> some View {
        let top = Array(simulation.teams.prefix(10))
        let maxP = top.first?.champion ?? 1
        let ensemble = metrics.models["ensemble"]

        return Screen {
            VStack(alignment: .leading, spacing: 14) {
                OfflineBanner(show: offline)
                HeaderView(
                    title: "FIFA World Cup 2026 win probabilities",
                    subtitle: "\(compactNumber(simulation.nSims)) Monte Carlo tournaments over the official bracket, driven by gradient boosting, Bayesian Poisson, graph neural nets, and a stacking ensemble."
                )

                LazyVGrid(columns: [GridItem(.flexible()), GridItem(.flexible())], spacing: 10) {
                    StatCard(label: "train matches", value: compactNumber(metrics.splits.trainRows), sub: "through \(metrics.splits.testStart)")
                    StatCard(label: "holdout", value: compactNumber(metrics.splits.testRows), sub: "2023 to data cut")
                    StatCard(label: "log loss", value: ensemble?.logLoss.formatted(.number.precision(.fractionLength(4))) ?? "-", sub: "accuracy \(pct(ensemble?.accuracy ?? 0))")
                    StatCard(label: "simulations", value: compactNumber(simulation.nSims), sub: "+\(simulation.posteriorDraws ?? 0) posterior draws")
                }

                Panel("Championship Odds") {
                    VStack(spacing: 10) {
                        ForEach(Array(top.enumerated()), id: \.element.id) { index, team in
                            HStack {
                                Text("\(index + 1)")
                                    .font(.system(size: 11, design: .monospaced))
                                    .foregroundStyle(Color.dim)
                                    .frame(width: 22)
                                BarRow(
                                    label: team.team,
                                    value: team.champion,
                                    maxValue: maxP,
                                    detail: pct(team.champion),
                                    color: index == 0 ? .gold : .accentGreen
                                )
                            }
                        }
                    }
                }

                Panel("Most Likely Finals") {
                    VStack(spacing: 9) {
                        ForEach(simulation.finals.prefix(8)) { final in
                            HStack {
                                Text(final.teams.joined(separator: " vs "))
                                    .font(.caption)
                                    .foregroundStyle(Color.ink)
                                    .lineLimit(1)
                                Spacer()
                                Text(pct(final.prob))
                                    .font(.system(size: 12, design: .monospaced))
                                    .foregroundStyle(Color.dim)
                            }
                        }
                    }
                }
            }
        }
    }

    private func load() async {
        do {
            async let sim: LoadResult<Simulation> = api.get("/api/simulation/latest", fallback: "simulation_latest.json")
            async let met: LoadResult<MetricsArtifact> = api.get("/api/models/metrics", fallback: "metrics.json")
            let (simResult, metResult) = try await (sim, met)
            simulation = simResult.value
            metrics = metResult.value
            offline = simResult.offline || metResult.offline
        } catch {
            self.error = error.localizedDescription
        }
    }
}
