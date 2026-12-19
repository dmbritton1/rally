// Streaming speech-to-text helper. stdin: 16 kHz mono s16le PCM. stdout: one JSON line per result.
// {"ready":true} | {"text":..., "final":bool, "fed":seconds of audio received so far, "end":audio time the result covers}
// SIGUSR1 = finalize everything heard so far (sent when the policy ends a turn).
import AVFoundation
import Foundation
import Speech

@main struct STT {
  static func emit(_ o: [String: Any]) {
    var d = try! JSONSerialization.data(withJSONObject: o); d.append(10); FileHandle.standardOutput.write(d)
  }
  final class Clock: @unchecked Sendable { private let l = NSLock(); private var n = 0
    func add(_ k: Int) { l.lock(); n += k; l.unlock() }; var s: Double { l.lock(); defer { l.unlock() }; return Double(n) / 16000 } }

  static func main() async throws {
    guard let loc = await SpeechTranscriber.supportedLocale(equivalentTo: Locale(identifier: "en-US")) else { fatalError("no en-US") }
    let fast = !CommandLine.arguments.contains("--accurate")
    let tr = SpeechTranscriber(locale: loc, transcriptionOptions: [], reportingOptions: fast ? [.volatileResults, .fastResults] : [.volatileResults], attributeOptions: [.audioTimeRange])
    if let req = try await AssetInventory.assetInstallationRequest(supporting: [tr]) { emit(["installing": true]); try await req.downloadAndInstall() }
    let fmt = await SpeechAnalyzer.bestAvailableAudioFormat(compatibleWith: [tr])!
    let src = AVAudioFormat(commonFormat: .pcmFormatInt16, sampleRate: 16000, channels: 1, interleaved: true)!
    guard fmt.sampleRate == 16000, fmt.channelCount == 1, fmt.commonFormat == .pcmFormatInt16 else { fatalError("unexpected format \(fmt)") }
    let an = SpeechAnalyzer(modules: [tr]); try await an.prepareToAnalyze(in: fmt)
    let (seq, cont) = AsyncStream.makeStream(of: AnalyzerInput.self); let clock = Clock()
    let out = Task { for try await r in tr.results {
      emit(["text": String(r.text.characters), "final": r.isFinal, "fed": clock.s, "start": r.range.start.seconds, "end": r.range.end.seconds]) } }
    signal(SIGUSR1, SIG_IGN); let sig = DispatchSource.makeSignalSource(signal: SIGUSR1, queue: .global())
    sig.setEventHandler { Task { try? await an.finalize(through: nil); emit(["finalized": true, "fed": clock.s]) } }; sig.resume()
    try await an.start(inputSequence: seq); emit(["ready": true])
    Thread.detachNewThread {   // blocking reads stay off the async threads
      var rest = Data()
      while true {
        let d = FileHandle.standardInput.availableData; if d.isEmpty { break }
        rest.append(d); let n = rest.count / 2; if n == 0 { continue }
        let b = AVAudioPCMBuffer(pcmFormat: src, frameCapacity: AVAudioFrameCount(n))!; b.frameLength = AVAudioFrameCount(n)
        rest.prefix(n * 2).withUnsafeBytes { _ = memcpy(b.int16ChannelData![0], $0.baseAddress!, n * 2) }
        rest = Data(rest.dropFirst(n * 2)); clock.add(n); cont.yield(AnalyzerInput(buffer: b))
      }
      cont.finish(); Task { try? await an.finalizeAndFinishThroughEndOfInput() }
    }
    try await out.value; emit(["done": true])
  }
}
