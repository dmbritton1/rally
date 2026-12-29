# Design notes

Written early on, so some settings have changed since: the code is right where they differ. Files it mentions that aren't here were left out on purpose.

2026-12-10. Labels: **[M]** measured on this Mac, **[S]** sourced, **[E]** my estimate, **[V]** my view.
Sources: Phase 1, Phase 2, trials. Voice, speech recognition and language model figures come from `prototype/results/` and `prototype/speed.py`.

## Recommendation

**Design A: everything local, with turn-1-mini deciding and the reply prepared early.** [V]

- The detector plus silence length decides when to speak. No decision model is in the loop.
- A reply is drafted silently at the first hint that you're done, and spoken only when the detector is confident. This hides the language model's delay inside the pause.
- When you talk over the assistant, it lowers its voice at once, then decides whether to stop.
- The language model sits behind a standard address, so switching to a cloud model is one setting.

This differs from the brief's starting assumption. A decision model on every partial took 0.8 to 1.6 s for four questions [M] and added no measurable accuracy [M].

## Status: built and tested on recordings

The prototype is in `prototype/`. Live sessions: test 1, test 2. Settings below include its fixes; the table here is from before them.

| Measure | Limit, set before testing | Batch 1 (60 turns) | Batch 2, after speed fixes (60 other turns) | Accented (60 turns) |
|---|---|---|---|---|
| Mid-turn pauses cut off | 12% | 8.5% (10 of 117) | **16.0%** (12 of 75) | 19.0% (12 of 63) |
| Mean time to first sound | 1.0 s | **1.05 s** | 0.77 s | 0.76 s |
| Peak memory | 2.0 GB | 1.87 GB | 1.81 GB | 2.01 GB |

**No single batch passed every limit** (failures in bold; accented turns had no limit). Two reasons:

- **Batch 1 was too slow.** I fixed that by speaking from the first clause and having the model read the conversation as soon as you start talking.
- **Batch 2's cut-offs are mostly luck of the draw.** The decision rules barely changed, and the live loop matched the faster offline test on the same turns (12 wrong starts against 13). Random batches of 60 range from about 4% to 18%. My test was too small for this measure.

**The numbers to trust for cut-offs** use every turn, with the prototype's own voice detection:

| Turns | Prototype | Silence timer at about the same delay (~0.7 s) |
|---|---|---|
| `general`, 400 turns (settings tuned here) | **10.5%** | 22.6% |
| `accented`, 800 turns (never tuned on) | **16.3%** | 32.2% |

**Interruptions, with generated speech only:** 12 of 12 real interruptions stopped the reply, in about 0.7 s. 10 of 12 "mm-hmm"s didn't. The other two paused it, and it then carried on by itself.

**Found along the way:**
- Apple's recognizer sometimes drops a short phrase when asked to finish early, returning only ".". The prototype keeps the words already shown. A test covers the cases seen.
- With a game running, 40 short turns took 1.9 s on average to first sound, and 9 needed the holding phrase. These turns also started with an unread conversation, so not all of the slowdown is the game.
- Short replies are the weak spot: 5 of 18 pauses in that small set were cut off.

## 1. Three designs

| | A. Local (recommended) | B. Local ears, cloud second opinion | C. Pipecat |
|---|---|---|---|
| Turn decision | turn-1-mini + silence | A, plus hosted `clef` only at uncertain pauses | Pipecat's classifier + Smart Turn |
| Language model | Local 1.5B | Cloud | Either |
| Works offline | Yes | Falls back to A | Depends on setup |
| Privacy | Nothing leaves the Mac | Text leaves the Mac | Depends on setup |
| Main benefit | Fast, simple, small | Better answers; may judge meaning better | Best maintained |
| Main risk | Small model gives weak answers | Network delay; benefit unproven | No echo canceller that I found; more than one user needs |

**Processes in A**

```
mic -> Apple echo cancellation -> 16 kHz audio
        |-> Silero VAD + turn-1-mini --> turn policy --> listen / prepare / speak / lower / yield
        '-> Apple speech recognition --> words ----^          |
speaker <- same audio engine <- Phonon voice <- sentences <- language model (Ollama)
```

| Process | Does | Why |
|---|---|---|
| Python 3.12 | Audio, VAD, detector, policy, voice | The vetted parts are Python or have Python bindings |
| Swift helper (`stt`) | Streams audio in, words out | Apple's recognizer is Swift only |
| Ollama | Language model | Already installed; runs apart, so a stall can't block listening |

Inside Python, one thread runs audio and the policy and never waits on anything slow. Reply generation and speech synthesis run on their own threads, started fresh for each draft. [ARCHITECTURE.md](ARCHITECTURE.md) shows the current layout.

**Change from Phase 2:** I recommended forking macvoice. I now reuse four of its modules unchanged (echo cancellation, VAD, voice, language model client). Its speech recognizer used about 1.2 GB [S], and Apple's shows about 73 MB [M].

## 2. Memory and disk

| Component | Memory | Disk |
|---|---|---|
| Python with VAD, voice and audio libraries | 360 MB [M] | 0.5 GB [M] |
| turn-1-mini | ~45 MB [M] | 22 MB |
| Apple speech recognition | ~73 MB [M]; may exclude Neural Engine memory | Managed by macOS |
| Phonon voice | Included above | ~103 MB [S] |
| Language model, `qwen2.5:1.5b` | 1.1 GB [M] | ~1 GB |
| Echo cancellation | ~70 MB [S] | 0 |
| **Total** | **~1.65 GB** | **~1.6 GB** |

**It fits.** A 4B model does not, realistically: it peaked at 3.9 GB on an 8 GB M2 [S, [oMLX run](https://omlx.ai/benchmarks/z2fb7lal)]. Keep 2 GB of disk free, because macOS took 2 GB for swap during the trials [M]. I deleted the two rejected decision models (1.7 GB) after free space fell to 763 MB. The benchmark audio (568 MB) can go too.

## 3. Latency

From the moment you stop speaking:

| Step | Time | When |
|---|---|---|
| Pause before drafting starts | 200 ms | Setting |
| Transcript finalized on request | 40 ms, p95 80 [M] | During the pause |
| Language model, first sentence | 325 ms, p95 597 [M] | During the pause |
| Voice, first audio | 6 ms, p95 8 [M] | During the pause |
| **Draft ready** | **~570 ms** | |
| **Detector commits** | **mean 669 ms [M]** | **This sets the delay** |
| **First sound sent to the speaker** | **mean 774 ms, p50 630, p95 1306 [M]** | 57% start within 50 ms of the decision |
| Audio output | ~30 ms [E] | After that |

**A slow language model only costs you time once it exceeds the pause.** Drafting at a detector score above 0.1 gave a head start on 98% of true endings, and wasted 0.54 drafts per turn in the prototype [M].

If something fails:

| Failure | Behaviour |
|---|---|
| Language model slow or down | Keep listening. After 2 s, say a short holding phrase |
| Detector fails | Silence timer at 1.0 s (10% cut-offs [M]) |
| Speech recognition fails | Restart the helper (0.13 s [M]) |
| Hosted decision model slow (design B) | Ignore it; A's decision stands |

## 4. Combining the signals

| Option | Verdict |
|---|---|
| Fixed thresholds | **Start here**, with two levels |
| Two levels (hysteresis) | Draft at a low score, speak at a high one |
| Small learned policy | Later. Fitted on the benchmark, it gave 24.5% against 25.7% cut-offs at 300 ms, too small to trust [M] |

Starting settings, chosen on eot-bench `general`:

| Setting | Value |
|---|---|
| Draft | score > 0.10 after 200 ms of silence, or any score after 900 ms |
| Speak | score > 0.15 after 600 ms of silence. Needs 0.5 if your words are clearly unfinished ("during the"), 0.3 just after a wrong start |
| Give up waiting | 2.5 s of silence, or 4 s when the score stays under 0.05, your words are unfinished, or it just made a wrong start |

Detector scores are not true probabilities, so thresholds are picked by outcome (cut-offs against delay), never read as "90% sure". Revisit a learned policy once you have about 200 labeled pauses of your own [E].

## 5. Out-of-date work

- **No model call per partial.** Work starts at a pause, so there's nothing to debounce.
- **Every turn has a version number.** New speech raises it. Anything that arrives with an old number is dropped.
- **Cancel by closing the connection** to the language model, and drop late output anyway.
- **Revised transcripts:** if the final words differ from the draft's words, redraft. Ignore case and punctuation.
- **Nothing is spoken or saved to history until the turn commits.**

## 6. Interruptions and echo

turn-1-mini's interruption output decides in about 1.1 s on one channel [S] and needs PyTorch. That's too slow to stop speech, so:

1. **Lower the voice** after about 100 ms of your speech.
2. **Stop** if you keep talking for 900 ms, or say a word such as "stop" or "wait".
3. **Return to full volume** if you go quiet first, or only say "yeah", "mm-hmm" or "okay". Any other word of three letters or more counts as you carrying on.
4. **Recover from mistakes.** If a long "mm-hmm" stopped it, it carries on. If it started within a pause and you keep talking, your two halves are joined. After a plain "stop" or "wait", it stays quiet.

Keep only the words actually spoken in the history. All three timings are starting guesses [E] that need your voice.

**Headphones aren't required, but test with them first.** Apple's echo cancellation should allow open speakers: macvoice's author measured echo falling from -21 to -78 dBFS on an M5 [S]. Starting with headphones separates turn-taking faults from echo faults.

## 7. Evaluation

| Measure | Definition |
|---|---|
| False cut-in | Assistant starts during a mid-turn pause |
| Response delay | Your last word to its first sound |
| Missed interruption | It talks on for more than 1 s over a real interruption |
| False stop | It stops for "mm-hmm" or a noise |
| Self-interruption | Its own voice stops it |

**Data:** eot-bench for pauses. Your own recordings for the last three, since no open audio set I found covers them on this hardware: about 40 real turns, 20 interruptions and 20 backchannels.

**Compare against:** a silence timer at the same mean delay, and Smart Turn v3.2.

## 8. Component picks

| Part | Pick | Fallback |
|---|---|---|
| Speech recognition | Apple SpeechTranscriber | FluidAudio Parakeet 120M |
| VAD | Silero v6 | none needed |
| Turn detector | turn-1-mini v1, ONNX | Smart Turn v3.2 |
| Voice | Phonon 31M | Pocket TTS |
| Language model | `qwen2.5:1.5b` for testing | A cloud model for daily use |

**Where cloud makes sense** [V]: the language model, because a 1.5B model's answers are weak and drafting early hides much of the network delay. Ollama says it doesn't store or train on cloud prompts [S, [FAQ](https://docs.ollama.com/cloud/faq.md)]. I haven't measured its delay from your Mac.

**Hosted decision model:** `clef` costs $0.24 per million input tokens [S, [pricing](https://ollama.com/pricing)]. Testing it on the 1,105 trial pauses would cost about $0.15 [E]. Its page lists a 209 ms median, without saying whether that includes the network.

## 9. First experiment

Play recorded turns through the whole system at live speed, with no mic or speaker. It must work from its own VAD and speech recognition, not the benchmark's labels.

Limits set before running, on 60 `general` turns:

| Measure | Pass |
|---|---|
| Mid-turn pauses (200 ms or longer) cut off | 12% or fewer |
| Mean delay, end of speech to first audio | 1.0 s or less |
| Peak memory, including the language model | 2.0 GB or less |
| Cut-offs against a silence timer at the same mean delay | Lower |

Also run 60 `accented` turns. The settings were not tuned on them, so they're the fairer test; they're reported, not pass/fail.

## 10. Open questions

| # | Question | Default |
|---|---|---|
| 1 | Cloud or local language model? | Local until you approve sending text |
| 2 | Does echo cancellation work on your speakers? | Headphones first |
| 3 | Which matters more: fast replies or never being cut off? | Middle: ~10% cut-offs, ~0.7 s |
| 4 | Do the interruption timings suit how you talk? | 100 ms lower, 900 ms stop (raised from 600 after live test 1) |
| 5 | Is a hosted decision model worth testing? | No, unless meaning-based judgement is a goal in itself |
| 6 | English only? | Yes; turn-1-mini is English only |
