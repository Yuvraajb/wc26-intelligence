import SwiftUI

struct BayesianView: View {
    @State private var updates: [String: [PosteriorStep]] = [:]
    @State private var posteriors: [BayesianPosterior] = []
    @State private var selectedTeam = ""
    @State private var offline = false
    private let api = APIClient()

    var body: some View {
        Group {
            if !updates.isEmpty {
                content
            } else {
                LoadingView()
            }
        }
        .navigationTitle("Bayesian")
        .task { await load() }
    }

    private var content: some View {
        let steps = updates[selectedTeam] ?? []

        return Screen {
            VStack(alignment: .leading, spacing: 14) {
                OfflineBanner(show: offline)
                HeaderView(
                    title: "Bayesian laboratory",
                    subtitle: "A Poisson attack/defense model with Laplace-approximated posteriors. Watch beliefs update match by match."
                )

                Picker("Team", selection: $selectedTeam) {
                    ForEach(updates.keys.sorted(), id: \.self) { Text($0).tag($0) }
                }
                .pickerStyle(.segmented)

                Panel("Posterior Attack Rating") {
                    AttackLine(steps: steps)
                        .frame(height: 220)
                }

                Panel("Match-by-Match") {
                    VStack(spacing: 8) {
                        ForEach(steps) { step in
                            VStack(alignment: .leading, spacing: 4) {
                                HStack {
                                    Text(step.date)
                                        .font(.system(size: 11, design: .monospaced))
                                        .foregroundStyle(Color.dim)
                                    Text(step.opponent)
                                        .font(.caption)
                                        .foregroundStyle(Color.ink)
                                        .lineLimit(1)
                                    Spacer()
                                    Text("\(step.score) \(step.actual)")
                                        .font(.system(size: 11, design: .monospaced))
                                        .foregroundStyle(step.actual == "win" ? Color.accentGreen : step.actual == "loss" ? Color.loss : Color.gold)
                                }
                                HStack {
                                    Text("p(win) \(pct(step.predictedWinProb))")
                                    Spacer()
                                    Text("atk \(step.attack, specifier: "%.2f") +/- \(step.attackSd, specifier: "%.2f")")
                                }
                                .font(.system(size: 11, design: .monospaced))
                                .foregroundStyle(Color.dim)
                            }
                            .padding(.vertical, 3)
                        }
                    }
                }

                Panel("Attack vs Defense") {
                    PosteriorScatter(points: Array(posteriors.prefix(40)))
                        .frame(height: 320)
                }
            }
        }
    }

    private func load() async {
        do {
            async let u: LoadResult<[String: [PosteriorStep]]> = api.get("/api/bayesian/updates", fallback: "bayesian_updates.json")
            async let p: LoadResult<[BayesianPosterior]> = api.get("/api/bayesian/posteriors", fallback: "bayesian_posteriors.json")
            let (updatesResult, posteriorResult) = try await (u, p)
            updates = updatesResult.value
            posteriors = posteriorResult.value
            selectedTeam = updatesResult.value.keys.sorted().first ?? ""
            offline = updatesResult.offline || posteriorResult.offline
        } catch {
            print(error.localizedDescription)
        }
    }
}

struct AttackLine: View {
    let steps: [PosteriorStep]

    var body: some View {
        GeometryReader { proxy in
            let values = steps.map(\.attack)
            let minY = (values.min() ?? 0) - 0.15
            let maxY = (values.max() ?? 1) + 0.15
            ZStack {
                Path { path in
                    for (index, step) in steps.enumerated() {
                        let point = point(index: index, value: step.attack, count: steps.count, minY: minY, maxY: maxY, size: proxy.size)
                        index == 0 ? path.move(to: point) : path.addLine(to: point)
                    }
                }
                .stroke(Color.accentGreen, lineWidth: 2)

                ForEach(Array(steps.enumerated()), id: \.element.id) { index, step in
                    let center = point(index: index, value: step.attack, count: steps.count, minY: minY, maxY: maxY, size: proxy.size)
                    let top = point(index: index, value: step.attack + 1.96 * step.attackSd, count: steps.count, minY: minY, maxY: maxY, size: proxy.size)
                    let bottom = point(index: index, value: step.attack - 1.96 * step.attackSd, count: steps.count, minY: minY, maxY: maxY, size: proxy.size)
                    Path { path in
                        path.move(to: top)
                        path.addLine(to: bottom)
                    }
                    .stroke(Color.accentGreen.opacity(0.3), lineWidth: 1)
                    Circle()
                        .fill(Color.accentGreen)
                        .frame(width: 6, height: 6)
                        .position(center)
                }
            }
        }
    }

    private func point(index: Int, value: Double, count: Int, minY: Double, maxY: Double, size: CGSize) -> CGPoint {
        let x = count <= 1 ? size.width / 2 : CGFloat(index) / CGFloat(count - 1) * size.width
        let y = size.height * CGFloat(1 - (value - minY) / max(0.0001, maxY - minY))
        return CGPoint(x: x, y: y)
    }
}

struct PosteriorScatter: View {
    let points: [BayesianPosterior]

    var body: some View {
        GeometryReader { proxy in
            let attacks = points.map(\.attack)
            let defenses = points.map(\.defense)
            let minX = attacks.min() ?? -1
            let maxX = attacks.max() ?? 1
            let minY = defenses.min() ?? -1
            let maxY = defenses.max() ?? 1
            ZStack {
                ForEach(points) { point in
                    let x = 20 + (proxy.size.width - 40) * CGFloat((point.attack - minX) / max(0.0001, maxX - minX))
                    let y = 20 + (proxy.size.height - 40) * CGFloat(1 - (point.defense - minY) / max(0.0001, maxY - minY))
                    Circle()
                        .fill(Color.accentCyan.opacity(0.82))
                        .frame(width: 9, height: 9)
                        .position(x: x, y: y)
                    if point.strength > 1.35 {
                        Text(point.team)
                            .font(.system(size: 9, design: .monospaced))
                            .foregroundStyle(Color.dim)
                            .position(x: x + 22, y: y)
                    }
                }
            }
        }
    }
}
