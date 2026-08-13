import SwiftUI

struct EmbeddingsView: View {
    @State private var artifact: EmbeddingsArtifact?
    @State private var method = "tsne"
    @State private var selected: EmbeddingTeam?
    @State private var offline = false
    private let api = APIClient()

    var body: some View {
        Group {
            if let artifact {
                content(artifact)
            } else {
                LoadingView()
            }
        }
        .navigationTitle("Embeddings")
        .task { await load() }
    }

    private func content(_ artifact: EmbeddingsArtifact) -> some View {
        Screen {
            VStack(alignment: .leading, spacing: 14) {
                OfflineBanner(show: offline)
                HeaderView(
                    title: "Learned team embeddings",
                    subtitle: "32-dimensional team vectors from the \(artifact.gnnArch.uppercased()) encoder, projected to 2D. Clusters emerge from match topology and strength."
                )

                Picker("Projection", selection: $method) {
                    ForEach(artifact.methods, id: \.self) { Text($0.uppercased()).tag($0) }
                }
                .pickerStyle(.segmented)

                Panel("Projection") {
                    EmbeddingScatter(teams: artifact.teams, method: method, selected: $selected)
                        .frame(height: 390)
                }

                Panel("Inspector") {
                    if let selected {
                        VStack(spacing: 10) {
                            Text(selected.team)
                                .font(.headline)
                                .foregroundStyle(Color.ink)
                                .frame(maxWidth: .infinity, alignment: .leading)
                            HStack {
                                Text("Elo").foregroundStyle(Color.dim)
                                Spacer()
                                Text("\(Int(selected.elo))").font(.system(.caption, design: .monospaced))
                            }
                            HStack {
                                Text("Graph community").foregroundStyle(Color.dim)
                                Spacer()
                                Text("#\(selected.community)").font(.system(.caption, design: .monospaced))
                            }
                        }
                    } else {
                        Text("Tap a point. Size encodes Elo; color encodes graph community.")
                            .font(.caption)
                            .foregroundStyle(Color.dim)
                    }
                }
            }
        }
    }

    private func load() async {
        do {
            let result: LoadResult<EmbeddingsArtifact> = try await api.get("/api/embeddings", fallback: "embeddings.json")
            artifact = result.value
            method = result.value.methods.contains("tsne") ? "tsne" : result.value.methods.first ?? "pca"
            offline = result.offline
        } catch {
            print(error.localizedDescription)
        }
    }
}

struct EmbeddingScatter: View {
    let teams: [EmbeddingTeam]
    let method: String
    @Binding var selected: EmbeddingTeam?

    var body: some View {
        GeometryReader { proxy in
            let projected = projection(in: proxy.size)
            ZStack {
                ForEach(projected, id: \.team.id) { item in
                    Circle()
                        .fill(communityColors[item.team.community % communityColors.count])
                        .opacity(selected == nil || selected?.team == item.team.team ? 0.9 : 0.25)
                        .frame(width: item.radius * 2, height: item.radius * 2)
                        .position(item.point)
                        .onTapGesture { selected = item.team }
                }
                ForEach(projected.filter { $0.team.elo > 1950 }, id: \.team.id) { item in
                    Text(item.team.team)
                        .font(.system(size: 9, design: .monospaced))
                        .foregroundStyle(Color.dim)
                        .position(x: item.point.x + 20, y: item.point.y)
                }
            }
        }
    }

    private func projection(in size: CGSize) -> [(team: EmbeddingTeam, point: CGPoint, radius: CGFloat)] {
        let coords = teams.compactMap { team -> (EmbeddingTeam, [Double])? in
            guard let xy = team.coordinates(for: method), xy.count >= 2 else { return nil }
            return (team, xy)
        }
        let xs = coords.map { $0.1[0] }
        let ys = coords.map { $0.1[1] }
        guard let minX = xs.min(), let maxX = xs.max(), let minY = ys.min(), let maxY = ys.max() else { return [] }
        return coords.map { team, xy in
            let x = 20 + (size.width - 40) * CGFloat((xy[0] - minX) / max(0.0001, maxX - minX))
            let y = 20 + (size.height - 40) * CGFloat(1 - (xy[1] - minY) / max(0.0001, maxY - minY))
            let radius = CGFloat(max(3, 3.5 + (team.elo - 1300) / 380))
            return (team, CGPoint(x: x, y: y), radius)
        }
    }
}
