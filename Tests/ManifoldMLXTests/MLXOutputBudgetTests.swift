import ManifoldInference
@_spi(Testing) import ManifoldMLX
import XCTest

final class MLXOutputBudgetTests: XCTestCase {
  private func upstreamLimit(
    output: Int?, thinking: Int? = nil, markers: ThinkingMarkers? = nil,
    dialect: MLXToolDialect = .unknown, tools: [ToolDefinition] = []
  ) async throws -> Int? {
    let mock = MockMLXModelContainer()
    mock.tokensToYield = ["answer"]
    let backend = MLXBackend()
    backend._inject(mock, dialect: dialect)
    var config = GenerationConfig()
    config.maxOutputTokens = output
    config.maxThinkingTokens = thinking
    config.tools = tools
    let stream = try backend.generate(
      prompt: "hi", systemPrompt: nil, config: config,
      hints: GenerationRuntimeHints(thinkingMarkers: markers)
    )
    for try await _ in stream.events {}
    return try XCTUnwrap(mock.lastParameters).maxTokens
  }

  func test_outputBudgetReachesUpstreamEvenWhenMistralBuffersText() async throws {
    let tool = ToolDefinition(
      name: "weather", description: "Weather", parameters: .object([:])
    )
    let limit = try await upstreamLimit(output: 8, dialect: .mistral, tools: [tool])
    XCTAssertEqual(limit, 8, "The parser must not be the only generation budget gate")
  }

  func test_nilOutputExplicitlyRemovesUpstreamCap() async throws {
    let limit = try await upstreamLimit(output: nil)
    XCTAssertNil(limit)
  }

  func test_thinkingReservationRequiresAnActiveThinkingParser() async throws {
    let plain = try await upstreamLimit(output: 8, thinking: 5)
    let thinking = try await upstreamLimit(output: 8, thinking: 5, markers: .qwen3)
    let automatic = try await upstreamLimit(output: 8, markers: .qwen3)
    let disabled = try await upstreamLimit(output: 8, thinking: 0, markers: .qwen3)
    XCTAssertEqual(plain, 8)
    XCTAssertEqual(thinking, 13)
    XCTAssertEqual(automatic, 16)
    XCTAssertEqual(disabled, 8)
  }

  func test_budgetArithmeticDoesNotOverflow() async throws {
    let limit = try await upstreamLimit(output: Int.max, thinking: Int.max, markers: .qwen3)
    XCTAssertEqual(limit, Int.max)
  }
}
