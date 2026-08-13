import Foundation

struct LoadResult<Value> {
    let value: Value
    let offline: Bool
}

enum APIError: LocalizedError {
    case badURL
    case missingFallback(String)
    case server(String)

    var errorDescription: String? {
        switch self {
        case .badURL:
            "The API URL is invalid."
        case .missingFallback(let name):
            "Bundled fallback \(name) is missing."
        case .server(let message):
            message
        }
    }
}

struct APIClient {
    var baseURL = URL(string: "http://localhost:8000")!

    private var decoder: JSONDecoder {
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        return decoder
    }

    private var encoder: JSONEncoder {
        let encoder = JSONEncoder()
        encoder.keyEncodingStrategy = .convertToSnakeCase
        return encoder
    }

    func get<T: Decodable>(_ path: String, fallback fallbackName: String) async throws -> LoadResult<T> {
        do {
            let value: T = try await request(path)
            return LoadResult(value: value, offline: false)
        } catch {
            let value: T = try decodeFallback(fallbackName)
            return LoadResult(value: value, offline: true)
        }
    }

    func post<Response: Decodable, Body: Encodable>(_ path: String, body: Body) async throws -> Response {
        guard let url = URL(string: path, relativeTo: baseURL) else { throw APIError.badURL }
        var request = URLRequest(url: url)
        request.httpMethod = "POST"
        request.timeoutInterval = 12
        request.setValue("application/json", forHTTPHeaderField: "content-type")
        request.httpBody = try encoder.encode(body)

        let (data, response) = try await URLSession.shared.data(for: request)
        try validate(response: response, data: data)
        return try decoder.decode(Response.self, from: data)
    }

    private func request<T: Decodable>(_ path: String) async throws -> T {
        guard let url = URL(string: path, relativeTo: baseURL) else { throw APIError.badURL }
        var request = URLRequest(url: url)
        request.timeoutInterval = 4
        let (data, response) = try await URLSession.shared.data(for: request)
        try validate(response: response, data: data)
        return try decoder.decode(T.self, from: data)
    }

    private func validate(response: URLResponse, data: Data) throws {
        guard let http = response as? HTTPURLResponse, !(200..<300).contains(http.statusCode) else { return }
        if let payload = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
           let detail = payload["detail"] as? String {
            throw APIError.server(detail)
        }
        throw APIError.server("Request failed with status \(http.statusCode).")
    }

    private func decodeFallback<T: Decodable>(_ name: String) throws -> T {
        let stem = name.replacingOccurrences(of: ".json", with: "")
        guard let url = Bundle.main.url(forResource: stem, withExtension: "json") else {
            throw APIError.missingFallback(name)
        }
        let data = try Data(contentsOf: url)
        return try decoder.decode(T.self, from: data)
    }
}
