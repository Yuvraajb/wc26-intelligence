import Foundation

struct TeamEnvelope: Decodable {
    let teams: [TeamRanking]
}

struct TeamRanking: Codable, Identifiable, Hashable {
    var id: String { team }
    let team: String
    let rank: Int
    let elo: Double
    let matches: Int
    let formPts5: Double?
    let lastMatch: String?
    let attack: Double?
    let defense: Double?
    let attackSd: Double?
    let defenseSd: Double?
}

struct Simulation: Codable {
    let generatedAt: String
    let tournament: String
    let nSims: Int
    let posteriorDraws: Int?
    let teams: [SimTeam]
    let finals: [FinalPair]
    let groupFixtures: [GroupFixture]
}

struct SimTeam: Codable, Identifiable, Hashable {
    var id: String { team }
    let team: String
    let group: String
    let elo: Double
    let r32: Double
    let r16: Double
    let qf: Double
    let sf: Double
    let final: Double
    let champion: Double
    let thirdPlace: Double
    let expPoints: Double
    let championMcSe: Double
    let championCi95: [Double]
    let championParamSd: Double?
    let championParamRange: [Double]?
    let groupPositions: [Double]
}

struct FinalPair: Codable, Identifiable {
    var id: String { teams.joined(separator: "-") }
    let teams: [String]
    let prob: Double
}

struct GroupFixture: Codable {
    let group: String
    let home: String
    let away: String
    let probs: [Double]
}

struct ModelMetric: Codable {
    let accuracy: Double
    let logLoss: Double
    let brier: Double
    let ece: Double
}

struct MetricsArtifact: Codable {
    let models: [String: ModelMetric]
    let stackingWeights: [String: Double]
    let gnnValidation: [String: GNNValidation]
    let bestGnnArch: String
    let tunedParams: [String: [String: Double]]
    let splits: DataSplits
}

struct GNNValidation: Codable {
    let arch: String
    let valLogLoss: Double
    let bestEpoch: Int
}

struct DataSplits: Codable {
    let trainRows: Int
    let testRows: Int
    let coreEnd: String
    let testStart: String
    let dataThrough: String
}

struct CalibrationBin: Codable, Identifiable {
    var id: String { "\(predicted)-\(observed)-\(count)" }
    let predicted: Double
    let observed: Double
    let count: Int
}

typealias CalibrationArtifact = [String: [String: [CalibrationBin]]]

struct ShapArtifact: Codable {
    let features: [String]
    let classes: [String]
    let meanAbs: [[Double]]
    let overall: [Double]
    let dependence: [String: DependenceSeries]
    let teamImportance: [String: [TeamImportance]]
}

struct DependenceSeries: Codable {
    let values: [Double]
    let shapHomeWin: [Double]
}

struct TeamImportance: Codable {
    let feature: String
    let importance: Double
}

struct EmbeddingsArtifact: Codable {
    let teams: [EmbeddingTeam]
    let methods: [String]
    let gnnArch: String
}

struct EmbeddingTeam: Codable, Identifiable, Hashable {
    var id: String { team }
    let team: String
    let elo: Double
    let community: Int
    let pca: [Double]
    let tsne: [Double]
    let umap: [Double]?

    func coordinates(for method: String) -> [Double]? {
        switch method {
        case "pca": pca
        case "umap": umap
        default: tsne
        }
    }
}

struct GraphArtifact: Codable {
    let nodes: [GraphNode]
    let links: [GraphLink]
}

struct GraphNode: Codable, Identifiable, Hashable {
    var id: String
    let elo: Double
    let community: Int
    let degree: Int
}

struct GraphLink: Codable, Identifiable {
    var id: String { "\(source)-\(target)" }
    let source: String
    let target: String
    let weight: Double
    let matches: Int
}

struct InfluenceItem: Codable, Identifiable {
    var id: String { team }
    let team: String
    let attention: Double
}

typealias InfluenceArtifact = [String: [InfluenceItem]]

struct PosteriorStep: Codable, Identifiable, Hashable {
    var id: String { "\(date)-\(opponent)-\(score)" }
    let date: String
    let opponent: String
    let isHome: Bool
    let predictedWinProb: Double
    let actual: String
    let score: String
    let attack: Double
    let attackSd: Double
    let defense: Double
    let defenseSd: Double
    let strength: Double
}

struct BayesianPosterior: Codable, Identifiable, Hashable {
    var id: String { team }
    let team: String
    let attack: Double
    let attackSd: Double
    let defense: Double
    let defenseSd: Double
    let strength: Double
}

struct PredictRequest: Encodable {
    let homeTeam: String
    let awayTeam: String
    let neutral: Bool
    let importance: String
}

struct SimulateRequest: Encodable {
    let nSims: Int
    let seed: Int
}

struct Prediction: Codable {
    let homeTeam: String
    let awayTeam: String
    let neutral: Bool
    let ensemble: [Double]
    let perModel: [String: [Double]]
    let bayesianCi: BayesianCI
    let scoreGrid: [[Double]]
    let shap: [ShapContribution]
    let classes: [String]
}

struct BayesianCI: Codable {
    let probs: [Double]
    let ciLow: [Double]
    let ciHigh: [Double]
    let expectedGoals: [Double]
}

struct ShapContribution: Codable, Identifiable {
    var id: String { feature }
    let feature: String
    let value: Double
    let shap: [String: Double]
}
