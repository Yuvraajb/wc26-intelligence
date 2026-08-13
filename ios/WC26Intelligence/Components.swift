import SwiftUI

extension Color {
    static let appBackground = Color(red: 0.03, green: 0.04, blue: 0.06)
    static let panel = Color(red: 0.07, green: 0.09, blue: 0.12)
    static let panel2 = Color(red: 0.10, green: 0.12, blue: 0.16)
    static let line = Color(red: 0.18, green: 0.22, blue: 0.28)
    static let ink = Color(red: 0.90, green: 0.94, blue: 0.98)
    static let dim = Color(red: 0.55, green: 0.61, blue: 0.68)
    static let accentGreen = Color(red: 0.20, green: 0.83, blue: 0.60)
    static let accentCyan = Color(red: 0.13, green: 0.83, blue: 0.93)
    static let gold = Color(red: 0.98, green: 0.75, blue: 0.14)
    static let loss = Color(red: 0.98, green: 0.36, blue: 0.45)
}

let communityColors: [Color] = [
    .accentGreen, .accentCyan, .gold, .pink, .purple, .orange, .mint, .blue, .red, .indigo
]

func pct(_ value: Double, digits: Int = 1) -> String {
    "\(String(format: "%.\(digits)f", value * 100))%"
}

func compactNumber(_ value: Int) -> String {
    NumberFormatter.localizedString(from: NSNumber(value: value), number: .decimal)
}

struct Screen<Content: View>: View {
    let content: Content

    init(@ViewBuilder content: () -> Content) {
        self.content = content()
    }

    var body: some View {
        ScrollView {
            content
                .padding(16)
        }
        .background(Color.appBackground.ignoresSafeArea())
    }
}

struct HeaderView: View {
    let title: String
    let subtitle: String

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text(title)
                .font(.system(.title2, design: .rounded, weight: .semibold))
                .foregroundStyle(Color.ink)
            Text(subtitle)
                .font(.footnote)
                .foregroundStyle(Color.dim)
                .fixedSize(horizontal: false, vertical: true)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(.bottom, 6)
    }
}

struct Panel<Content: View>: View {
    let title: String?
    let content: Content

    init(_ title: String? = nil, @ViewBuilder content: () -> Content) {
        self.title = title
        self.content = content()
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            if let title {
                Text(title.uppercased())
                    .font(.system(size: 11, weight: .semibold, design: .monospaced))
                    .foregroundStyle(Color.dim)
            }
            content
        }
        .padding(14)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Color.panel)
        .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
        .overlay(RoundedRectangle(cornerRadius: 8).stroke(Color.line, lineWidth: 1))
    }
}

struct OfflineBanner: View {
    let show: Bool

    var body: some View {
        if show {
            Text("Using bundled artifact snapshots. Live-only actions require the FastAPI backend on localhost:8000.")
                .font(.caption)
                .foregroundStyle(Color.gold)
                .padding(10)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(Color.gold.opacity(0.12))
                .clipShape(RoundedRectangle(cornerRadius: 8))
        }
    }
}

struct LoadingView: View {
    var body: some View {
        Screen {
            ProgressView("Loading")
                .tint(.accentGreen)
                .foregroundStyle(Color.dim)
                .frame(maxWidth: .infinity, minHeight: 240)
        }
    }
}

struct StatCard: View {
    let label: String
    let value: String
    let sub: String

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text(label.uppercased())
                .font(.system(size: 10, design: .monospaced))
                .foregroundStyle(Color.dim)
            Text(value)
                .font(.system(.title3, design: .rounded, weight: .semibold))
                .foregroundStyle(Color.ink)
                .minimumScaleFactor(0.7)
            Text(sub)
                .font(.caption2)
                .foregroundStyle(Color.dim)
                .lineLimit(2)
        }
        .padding(12)
        .frame(maxWidth: .infinity, minHeight: 92, alignment: .leading)
        .background(Color.panel)
        .clipShape(RoundedRectangle(cornerRadius: 8))
        .overlay(RoundedRectangle(cornerRadius: 8).stroke(Color.line, lineWidth: 1))
    }
}

struct BarRow: View {
    let label: String
    let value: Double
    let maxValue: Double
    var detail: String?
    var color: Color = .accentGreen

    var body: some View {
        HStack(spacing: 10) {
            Text(label)
                .font(.caption)
                .foregroundStyle(Color.ink)
                .lineLimit(1)
                .frame(width: 112, alignment: .leading)
            GeometryReader { proxy in
                ZStack(alignment: .leading) {
                    Capsule().fill(Color.panel2)
                    Capsule()
                        .fill(color.opacity(0.85))
                        .frame(width: proxy.size.width * min(1, max(0, value / maxValue)))
                }
            }
            .frame(height: 12)
            Text(detail ?? pct(value))
                .font(.system(size: 12, design: .monospaced))
                .foregroundStyle(Color.dim)
                .frame(width: 58, alignment: .trailing)
        }
    }
}

struct ProbabilityBar: View {
    let probs: [Double]
    let labels: [String]
    private let colors: [Color] = [.accentGreen, .gold, .loss]

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            GeometryReader { proxy in
                HStack(spacing: 0) {
                    ForEach(Array(probs.enumerated()), id: \.offset) { index, value in
                        colors[index % colors.count]
                            .opacity(0.85)
                            .frame(width: proxy.size.width * value)
                    }
                }
                .clipShape(RoundedRectangle(cornerRadius: 6))
            }
            .frame(height: 34)

            ForEach(Array(probs.enumerated()), id: \.offset) { index, value in
                HStack {
                    Circle().fill(colors[index % colors.count]).frame(width: 7, height: 7)
                    Text(labels[index])
                    Spacer()
                    Text(pct(value))
                        .font(.system(.caption, design: .monospaced))
                }
                .font(.caption)
                .foregroundStyle(Color.dim)
            }
        }
    }
}

struct MetricCell: View {
    let text: String
    var highlighted = false

    var body: some View {
        Text(text)
            .font(.system(size: 12, design: .monospaced))
            .foregroundStyle(highlighted ? Color.accentGreen : Color.dim)
            .frame(maxWidth: .infinity, alignment: .trailing)
    }
}
