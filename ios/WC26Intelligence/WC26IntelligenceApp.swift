import SwiftUI

@main
struct WC26IntelligenceApp: App {
    var body: some Scene {
        WindowGroup {
            RootView()
                .preferredColorScheme(.dark)
        }
    }
}

struct RootView: View {
    var body: some View {
        TabView {
            NavigationStack { OverviewView() }
                .tabItem { Label("Overview", systemImage: "trophy.fill") }

            NavigationStack { SimulatorView() }
                .tabItem { Label("Simulator", systemImage: "tablecells") }

            NavigationStack { PredictView() }
                .tabItem { Label("Predict", systemImage: "scope") }

            NavigationStack { ModelsView() }
                .tabItem { Label("Models", systemImage: "chart.xyaxis.line") }

            NavigationStack { ExploreView() }
                .tabItem { Label("Explore", systemImage: "point.3.connected.trianglepath.dotted") }
        }
        .tint(.accentGreen)
    }
}

struct ExploreView: View {
    enum Section: String, CaseIterable {
        case network = "Network"
        case embeddings = "Embeddings"
        case bayesian = "Bayesian"
    }

    @State private var section: Section = .network

    var body: some View {
        VStack(spacing: 0) {
            Picker("Explore", selection: $section) {
                ForEach(Section.allCases, id: \.self) { section in
                    Text(section.rawValue).tag(section)
                }
            }
            .pickerStyle(.segmented)
            .padding(.horizontal, 16)
            .padding(.vertical, 10)
            .background(Color.appBackground)

            switch section {
            case .network:
                NetworkView()
            case .embeddings:
                EmbeddingsView()
            case .bayesian:
                BayesianView()
            }
        }
        .background(Color.appBackground.ignoresSafeArea())
        .navigationTitle(section.rawValue)
        .navigationBarTitleDisplayMode(.inline)
    }
}
