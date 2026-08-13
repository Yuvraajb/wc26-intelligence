import SwiftUI

struct SimulatorView: View {
    @State private var simulation: Simulation?
    @State private var offline = false
    @State private var running = false
    @State private var error: String?
    private let api = APIClient()
    private let stageColumns: [(String, KeyPath<SimTeam, Double>)] = [
        ("R32", \.r32), ("R16", \.r16), ("QF", \.qf), ("SF", \.sf), ("Final", \.final), ("Champ", \.champion)
    ]

    var body: some View {
        Group {
            if let simulation {
                content(simulation)
            } else {
                LoadingView()
            }
        }
        .navigationTitle("Simulator")
        .task { await load() }
    }

    private func content(_ simulation: Simulation) -> some View {
        let groups = Dictionary(grouping: simulation.teams, by: \.group)
            .mapValues { $0.sorted { $0.expPoints > $1.expPoints } }
        let top = Array(simulation.teams.prefix(12))

        return Screen {
            VStack(alignment: .leading, spacing: 14) {
                OfflineBanner(show: offline)
                HeaderView(
                    title: "Tournament simulation",
                    subtitle: "\(compactNumber(simulation.nSims)) simulated World Cups with official 12-group format, third-place allocation, extra time, and penalties."
                )

                Button {
                    Task { await rerun() }
                } label: {
                    Label(running ? "Simulating" : "Re-simulate 5k", systemImage: "arrow.clockwise")
                        .frame(maxWidth: .infinity)
                }
                .buttonStyle(.borderedProminent)
                .tint(.accentGreen)
                .disabled(running || offline)

                if let error {
                    Text(error).font(.caption).foregroundStyle(Color.loss)
                }

                Panel("Advancement Funnel") {
                    VStack(spacing: 10) {
                        ForEach(top) { team in
                            VStack(alignment: .leading, spacing: 8) {
                                HStack {
                                    Text(team.team).font(.caption.weight(.medium)).foregroundStyle(Color.ink)
                                    Spacer()
                                    Text("xPts \(team.expPoints, specifier: "%.1f")")
                                        .font(.system(size: 11, design: .monospaced))
                                        .foregroundStyle(Color.dim)
                                }
                                HStack(spacing: 4) {
                                    ForEach(stageColumns, id: \.0) { label, keyPath in
                                        let value = team[keyPath: keyPath]
                                        VStack(spacing: 3) {
                                            Text(label)
                                                .font(.system(size: 8, design: .monospaced))
                                                .foregroundStyle(Color.dim)
                                            Text(pct(value, digits: value < 0.1 ? 1 : 0))
                                                .font(.system(size: 10, design: .monospaced))
                                                .foregroundStyle(value > 0.55 ? Color.appBackground : Color.ink)
                                                .frame(maxWidth: .infinity)
                                                .padding(.vertical, 6)
                                                .background(Color.accentGreen.opacity(min(0.9, max(0.08, value * 0.9))))
                                                .clipShape(RoundedRectangle(cornerRadius: 4))
                                        }
                                    }
                                }
                            }
                            .padding(.vertical, 4)
                        }
                    }
                }

                ForEach(groups.keys.sorted(), id: \.self) { group in
                    Panel("Group \(group)") {
                        VStack(spacing: 8) {
                            ForEach(groups[group] ?? []) { team in
                                HStack {
                                    Text(team.team).font(.caption).foregroundStyle(Color.ink)
                                    Spacer()
                                    Text("xPts \(team.expPoints, specifier: "%.1f")")
                                    Text("win \(pct(team.groupPositions.first ?? 0))")
                                    Text("adv \(pct(team.r32))")
                                        .foregroundStyle(Color.accentGreen)
                                }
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
            let result: LoadResult<Simulation> = try await api.get("/api/simulation/latest", fallback: "simulation_latest.json")
            simulation = result.value
            offline = result.offline
        } catch {
            self.error = error.localizedDescription
        }
    }

    private func rerun() async {
        running = true
        defer { running = false }
        do {
            simulation = try await api.post(
                "/api/simulation/run",
                body: SimulateRequest(nSims: 5000, seed: Int(Date().timeIntervalSince1970) % 100_000)
            )
            offline = false
            error = nil
        } catch {
            self.error = error.localizedDescription
        }
    }
}
