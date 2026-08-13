import SwiftUI

struct NetworkView: View {
    @State private var graph: GraphArtifact?
    @State private var influence: InfluenceArtifact = [:]
    @State private var minWeight = 2.5
    @State private var minElo = 1550.0
    @State private var selected: GraphNode?
    @State private var offline = false
    private let api = APIClient()

    var body: some View {
        Group {
            if let graph {
                content(graph)
            } else {
                LoadingView()
            }
        }
        .navigationTitle("Network")
        .task { await load() }
    }

    private func content(_ graph: GraphArtifact) -> some View {
        let nodes = graph.nodes.filter { $0.elo >= minElo }
        let keep = Set(nodes.map(\.id))
        let links = graph.links.filter { $0.weight >= minWeight && keep.contains($0.source) && keep.contains($0.target) }

        return Screen {
            VStack(alignment: .leading, spacing: 14) {
                OfflineBanner(show: offline)
                HeaderView(
                    title: "International football as a graph",
                    subtitle: "Nodes are teams, size is Elo, edges are weighted match histories, and colors are learned graph communities."
                )

                Panel {
                    VStack(alignment: .leading) {
                        Text("edge weight >= \(minWeight, specifier: "%.1f")")
                            .font(.caption).foregroundStyle(Color.dim)
                        Slider(value: $minWeight, in: 0.5...10, step: 0.5)
                        Text("elo >= \(Int(minElo))")
                            .font(.caption).foregroundStyle(Color.dim)
                        Slider(value: $minElo, in: 1300...1900, step: 25)
                        Text("\(nodes.count) teams · \(links.count) edges")
                            .font(.caption2).foregroundStyle(Color.dim)
                    }
                }

                Panel("Graph") {
                    GraphCanvas(nodes: nodes, links: links, selected: $selected)
                        .frame(height: 420)
                }

                Panel(selected.map { "GAT Attention - \($0.id)" } ?? "Team Inspector") {
                    if let selected {
                        VStack(spacing: 9) {
                            HStack {
                                Text("Elo").foregroundStyle(Color.dim)
                                Spacer()
                                Text("\(Int(selected.elo))").font(.system(.caption, design: .monospaced))
                            }
                            ForEach(influence[selected.id] ?? []) { item in
                                BarRow(label: item.team, value: item.attention, maxValue: 0.12, detail: String(format: "%.3f", item.attention), color: .accentCyan)
                            }
                        }
                    } else {
                        Text("Tap a node to inspect the graph-attention neighbors used to form its embedding.")
                            .font(.caption)
                            .foregroundStyle(Color.dim)
                    }
                }
            }
        }
    }

    private func load() async {
        do {
            async let g: LoadResult<GraphArtifact> = api.get("/api/graph", fallback: "graph.json")
            async let i: LoadResult<InfluenceArtifact> = api.get("/api/influence", fallback: "influence.json")
            let (graphResult, influenceResult) = try await (g, i)
            graph = graphResult.value
            influence = influenceResult.value
            offline = graphResult.offline || influenceResult.offline
        } catch {
            print(error.localizedDescription)
        }
    }
}

struct GraphCanvas: View {
    let nodes: [GraphNode]
    let links: [GraphLink]
    @Binding var selected: GraphNode?

    var body: some View {
        GeometryReader { proxy in
            let positions = positions(in: proxy.size)
            ZStack {
                ForEach(links.prefix(900)) { link in
                    if let a = positions[link.source], let b = positions[link.target] {
                        Path { path in
                            path.move(to: a)
                            path.addLine(to: b)
                        }
                        .stroke(Color.line.opacity(0.35), lineWidth: min(2.5, link.weight / 8))
                    }
                }

                ForEach(nodes) { node in
                    if let point = positions[node.id] {
                        Circle()
                            .fill(communityColors[node.community % communityColors.count])
                            .opacity(selected == nil || selected?.id == node.id ? 0.9 : 0.35)
                            .frame(width: radius(for: node) * 2, height: radius(for: node) * 2)
                            .position(point)
                            .onTapGesture { selected = node }
                    }
                }

                ForEach(nodes.filter { $0.elo > 1950 }) { node in
                    if let point = positions[node.id] {
                        Text(node.id)
                            .font(.system(size: 9, design: .monospaced))
                            .foregroundStyle(Color.dim)
                            .position(x: point.x + 18, y: point.y)
                    }
                }
            }
        }
    }

    private func radius(for node: GraphNode) -> CGFloat {
        CGFloat(4 + max(0, node.elo - 1300) / 115)
    }

    private func positions(in size: CGSize) -> [String: CGPoint] {
        let center = CGPoint(x: size.width / 2, y: size.height / 2)
        let maxRadius = min(size.width, size.height) * 0.43
        return Dictionary(uniqueKeysWithValues: nodes.enumerated().map { index, node in
            let ring = CGFloat(0.25 + Double(node.community % 5) * 0.14)
            let angle = Double(index) * 2.399963 + Double(node.community)
            let strength = CGFloat((node.elo - 1100) / 1200)
            let radius = maxRadius * min(1, ring + strength * 0.35)
            return (
                node.id,
                CGPoint(x: center.x + cos(angle) * radius, y: center.y + sin(angle) * radius)
            )
        })
    }
}
