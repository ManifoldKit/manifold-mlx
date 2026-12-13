import MLXLMCommon
import ManifoldContract
import ManifoldInference
@_spi(Testing) import ManifoldMLX
import XCTest
import os

/// A producer can finish its stream while it is still unwinding model work.
/// These tests keep that work alive explicitly, without touching Metal.
final class MLXGenerationSessionTests: XCTestCase {
  private actor TeardownGate {
    private var isOpen = false
    private var waiters: [CheckedContinuation<Void, Never>] = []

    func wait() async {
      if isOpen { return }
      await withCheckedContinuation { waiters.append($0) }
    }

    func open() {
      isOpen = true
      for waiter in waiters { waiter.resume() }
      waiters.removeAll()
    }
  }

  private actor ProducerContainer: MLXModelContainerProtocol {
    let gate: TeardownGate
    private var starts = 0
    private var prepares = 0
    private var caches = 0
    private var successorWorkObserved = false
    private let onSuccessorStart: @Sendable () -> Void

    init(gate: TeardownGate, onSuccessorStart: @escaping @Sendable () -> Void = {}) {
      self.gate = gate
      self.onSuccessorStart = onSuccessorStart
    }

    func prepare(messages: [[String: String]]) async throws -> MLXPreparedInput {
      prepares += 1
      if prepares > 1 { observeSuccessorWork() }
      return MLXPreparedInput(promptTokenIds: [1])
    }

    func prepare(chat: SendableChatMessages) async throws -> MLXPreparedInput {
      prepares += 1
      if prepares > 1 { observeSuccessorWork() }
      return MLXPreparedInput(promptTokenIds: [1])
    }

    func makeCache(parameters: GenerateParameters) async throws -> MLXPromptCache {
      caches += 1
      if caches > 1 { observeSuccessorWork() }
      let cache = KVCacheSimple()
      cache.offset = 1
      return MLXPromptCache([cache])
    }

    private func observeSuccessorWork() {
      guard !successorWorkObserved else { return }
      successorWorkObserved = true
      onSuccessorStart()
    }

    func workCounts() -> (prepares: Int, caches: Int, starts: Int) {
      (prepares, caches, starts)
    }

    func generate(
      input: MLXPreparedInput, cache: MLXPromptCache?, parameters: GenerateParameters
    ) async throws -> AsyncStream<Generation> {
      // The former driver can consume this stream but loses its producer
      // barrier, so the same fixture exposes premature completion there.
      try await generateSession(
        input: input, cache: cache, parameters: parameters, grammar: nil
      ).stream
    }

    func generateSession(
      input: MLXPreparedInput, cache: MLXPromptCache?, parameters: GenerateParameters,
      grammar: GBNFGrammar?
    ) async throws -> MLXGenerationSession {
      starts += 1
      let first = starts == 1
      if !first { observeSuccessorWork() }
      let (stream, continuation) = AsyncStream<Generation>.makeStream()
      let gate = gate
      let task = Task {
        continuation.yield(.chunk(first ? "first" : "second"))
        continuation.finish()
        // Deliberately cancellation-deaf teardown: cancel requests work to
        // stop, but only joining proves its resources are safe to release.
        if first { await gate.wait() }
      }
      return MLXGenerationSession(stream: stream, task: task)
    }
  }

  private func consume(
    _ stream: GenerationStream,
    firstToken: XCTestExpectation? = nil,
    finished: XCTestExpectation,
    prematureFinish: XCTestExpectation? = nil
  ) -> Task<Void, Never> {
    Task {
      do {
        for try await event in stream {
          if case .token = event { firstToken?.fulfill() }
        }
      } catch {
        XCTFail("Unexpected fixture stream error: \(error)")
      }
      prematureFinish?.fulfill()
      finished.fulfill()
    }
  }

  private func checkCaptureAfterGenerationInvalidation(_ invalidation: String?) async throws {
    let gate = TeardownGate()
    let backend = MLXBackend()
    backend._inject(ProducerContainer(gate: gate))
    addTeardownBlock {
      await gate.open()
      await backend.unloadAndWait()
    }
    let token = expectation(description: "turn reached genuine producer work")
    let finished = expectation(description: "turn completed after invalidation")
    let stream = try backend.generate(
      prompt: "hello", systemPrompt: nil, config: GenerationConfig())
    let consumer = consume(stream, firstToken: token, finished: finished)
    await fulfillment(of: [token], timeout: 2)
    if invalidation == "reset" { backend.resetConversation() }
    if invalidation == "wipe" { backend.secureWipe() }
    await gate.open()
    await fulfillment(of: [finished], timeout: 2)
    XCTAssertEqual(
      backend._hasPromptCacheSnapshotForTesting(), invalidation == nil,
      "Only a turn whose cache lineage is still valid may schedule capture work")
    consumer.cancel()
  }

  func test_resetDuringGenerationCannotPublishStaleCapture() async throws {
    try await checkCaptureAfterGenerationInvalidation("reset")
  }

  func test_secureWipeDuringGenerationCannotPublishStaleCapture() async throws {
    try await checkCaptureAfterGenerationInvalidation("wipe")
  }

  func test_uninterruptedGenerationStillPublishesCapture() async throws {
    try await checkCaptureAfterGenerationInvalidation(nil)
  }

  func test_publicCompletionWaitsForProducerAfterUpstreamStreamEnds() async throws {
    let gate = TeardownGate()
    let backend = MLXBackend()
    backend._inject(ProducerContainer(gate: gate))
    addTeardownBlock {
      await gate.open()
      await backend.unloadAndWait()
    }
    let token = expectation(description: "first text was forwarded")
    let finished = expectation(description: "public stream completed after producer teardown")
    let premature = expectation(description: "public stream must not outlive its producer")
    premature.isInverted = true
    let stream = try backend.generate(
      prompt: "hello", systemPrompt: nil, config: GenerationConfig())
    let consumer = consume(
      stream, firstToken: token, finished: finished, prematureFinish: premature)
    await fulfillment(of: [token], timeout: 2)
    await fulfillment(of: [premature], timeout: 0.05)
    await gate.open()
    await fulfillment(of: [finished], timeout: 2)
    consumer.cancel()
    await backend.unloadAndWait()
  }

  func test_unloadAndWaitJoinsCancelledProducer() async throws {
    let gate = TeardownGate()
    let backend = MLXBackend()
    backend._inject(ProducerContainer(gate: gate))
    addTeardownBlock {
      await gate.open()
      await backend.unloadAndWait()
    }
    let token = expectation(description: "generation is genuinely in flight")
    let streamFinished = expectation(description: "cancelled public stream completed")
    let stream = try backend.generate(
      prompt: "hello", systemPrompt: nil, config: GenerationConfig())
    let consumer = consume(stream, firstToken: token, finished: streamFinished)
    await fulfillment(of: [token], timeout: 2)

    let returned = expectation(description: "unload returned after teardown")
    let premature = expectation(description: "unload must wait for cancelled producer")
    premature.isInverted = true
    let unload = Task {
      await backend.unloadAndWait()
      premature.fulfill()
      returned.fulfill()
    }
    await fulfillment(of: [premature], timeout: 0.05)
    await gate.open()
    await fulfillment(of: [returned, streamFinished], timeout: 2)
    consumer.cancel()
    unload.cancel()
  }

  func test_immediateResendWaitsForCancelledProducerBeforeStartingSuccessor() async throws {
    let gate = TeardownGate()
    let prematureStart = expectation(
      description: "successor cannot prepare, create a cache or generate before predecessor drains")
    prematureStart.isInverted = true
    let backend = MLXBackend()
    backend._inject(ProducerContainer(gate: gate) { prematureStart.fulfill() })
    addTeardownBlock {
      await gate.open()
      await backend.unloadAndWait()
    }
    let token = expectation(description: "predecessor produced text before cancellation")
    let firstFinished = expectation(description: "predecessor completed")
    let first = try backend.generate(
      prompt: "first", systemPrompt: nil, config: GenerationConfig())
    let firstConsumer = consume(first, firstToken: token, finished: firstFinished)
    await fulfillment(of: [token], timeout: 2)
    backend.stopGeneration()
    XCTAssertFalse(backend.isGenerating, "Synchronous stop contract must remain intact")

    let secondFinished = expectation(description: "successor completed after predecessor drains")
    let second = try backend.generate(
      prompt: "second", systemPrompt: nil, config: GenerationConfig())
    let secondConsumer = consume(second, finished: secondFinished)
    await fulfillment(of: [prematureStart], timeout: 0.05)
    await gate.open()
    await fulfillment(of: [firstFinished, secondFinished], timeout: 2)
    firstConsumer.cancel()
    secondConsumer.cancel()
    await backend.unloadAndWait()
  }

  func test_stopBeforeTaskInstallCancelsReservedGenerationBeforeAnyModelWork() async throws {
    let gate = TeardownGate()
    await gate.open()
    let container = ProducerContainer(gate: gate)
    let backend = MLXBackend()
    backend._inject(container)
    addTeardownBlock {
      MLXBackend.setPreTaskInstallHookForTesting(nil)
      await gate.open()
      await backend.unloadAndWait()
    }
    let hookUsed = OSAllocatedUnfairLock(initialState: false)
    let successor = OSAllocatedUnfairLock<Result<GenerationStream, Error>?>(initialState: nil)
    MLXBackend.setPreTaskInstallHookForTesting { [weak backend] in
      let firstInvocation = hookUsed.withLock { used in
        if used { return false }
        used = true
        return true
      }
      guard firstInvocation, let backend else { return }
      backend.stopGeneration()
      do {
        let stream = try backend.generate(
          prompt: "successor", systemPrompt: nil, config: GenerationConfig())
        successor.withLock { $0 = .success(stream) }
      } catch {
        successor.withLock { $0 = .failure(error) }
      }
    }

    // Holding the MainActor through the synchronous launch/hook/install
    // sequence prevents either generation task from running before the stop.
    let predecessor = try await MainActor.run {
      try backend.generate(
        prompt: "cancel before install", systemPrompt: nil, config: GenerationConfig())
    }
    MLXBackend.setPreTaskInstallHookForTesting(nil)
    XCTAssertTrue(hookUsed.withLock { $0 })
    let successorResult = try XCTUnwrap(successor.withLock { $0 })
    let successorStream = try successorResult.get()
    let predecessorFinished = expectation(description: "cancelled reservation completed")
    let successorFinished = expectation(description: "successor passed the completed reservation")
    let predecessorConsumer = consume(predecessor, finished: predecessorFinished)
    let successorConsumer = consume(successorStream, finished: successorFinished)
    await fulfillment(of: [predecessorFinished, successorFinished], timeout: 2)
    predecessorConsumer.cancel()
    successorConsumer.cancel()

    let counts = await container.workCounts()
    XCTAssertEqual(counts.prepares, 1, "Cancelled reservation must not prepare a prompt")
    XCTAssertEqual(counts.caches, 1, "Cancelled reservation must not construct a cache")
    XCTAssertEqual(counts.starts, 1, "Only the successor may start a producer")
    await backend.unloadAndWait()
  }
}
