# Voice turn-taking

A local voice assistant that decides when you've finished talking, answers aloud, and stops when you talk over it. Built and tested on an Apple Silicon Mac. **It doesn't run on Windows yet:** two parts need replacing, described below.

## What's here

| File | What it does | Windows |
|---|---|---|
| `policy.py` | The turn-taking rules and settings. Pure logic | As is |
| `phrase_endpoint.py` | `--phrase`: also uses rhythm, pitch and wording | As is |
| `vendor/p99_onnx_stream.py`, `vendor/turn-1-mini.step.onnx` | The model that scores "has this person finished?" | As is, on the CPU |
| `vendor/macvoice/vad.py` | Voice detection. Downloads a 2 MB model once | As is, on the CPU |
| `overlap.py`, `playback.py`, `discourse.py` | Interruption checks, smooth starts, wording rules | As is |
| `vendor/macvoice/tts.py` | Voice output (Phonon) | `ptts` has a Windows package. Untested |
| `vendor/macvoice/llm.py` | Talks to any OpenAI-compatible server | As is |
| `voice.py` | The assistant: ties it all together | Small edits |
| `reason.py` | `--reason`: a second model for harder questions | One small edit |
| `stt.swift` | Speech recognition | **Replace** |
| `vendor/macvoice/audio_mac.py` | Microphone, speaker, echo cancellation | **Replace** |

"As is" means nothing in it is Mac-specific. None of it has been run on Windows.

[DESIGN.md](DESIGN.md) explains why it works this way.

## Start here

Python 3.12. These checks need no microphone, models or Mac:

```
python -m venv .venv
.venv\Scripts\activate          (Mac: source .venv/bin/activate)
pip install -r requirements.txt
python policy.py
python test_voice.py
python test_fixes.py
```

## Two ways to use it

**You already have an assistant with a microphone, speech recognition and a voice.** Take only the rules: `policy.py`, the two `turn-1-mini` files and `vad.py`. For every 32 ms of audio (512 samples, 16 kHz, mono, float32):

```python
detector.push(chunk)
for action in policy.push(vad(chunk), detector.last):
    ...   # draft, discard, speak, lower, ask, restore, stop
```

When the reply ends, call `policy.reply_finished()`. The top of `policy.py` says what each action means. `Loop.feed` and `Loop.act` in `voice.py` show them all handled, including the recognized words, which the rules also use.

**You want the whole thing on Windows.** Replace the two parts below, then make the small edits.

## Replacing the Mac parts

### 1. Speech recognition (`STT` in `voice.py`, and `stt.swift`)

It must give partial words while you're still talking. A recognizer that only returns text at the end won't work, because the rules look at your words during pauses and interruptions.

Either keep the `STT` class and write another helper program for it, or write a class with the same methods: `feed`, `text`, `clear`, `ask`, `settle`, `close`, plus the `ready` event and the `on_words` callback. The helper reads 16 kHz mono 16-bit audio on stdin and prints one JSON object per line:

| Line | Meaning |
|---|---|
| `{"ready": true}` | Listening |
| `{"text": "...", "final": false, "fed": 3.2, "start": 1.0, "end": 3.1}` | Words so far. Times are seconds of audio since it started |
| `{"finalized": true, "fed": 3.2}` | Everything up to `fed` is final |

The Mac version asks for final words with the `SIGUSR1` signal, which Windows doesn't have. Use another channel there. Two or more recognizers run at once: the extra ones check your first words when you interrupt.

### 2. Microphone and speaker (`audio_mac.py`)

Write a class with `start(on_chunk)`, `write(audio)`, `stop()`, `volume(0 to 1)`, `close()` and a `busy` property. `on_chunk` gets 512-sample, 16 kHz float32 chunks. `write` gets float32 at the voice's sample rate and must return at once. `stop` drops everything queued.

Use headphones at first. On open speakers it needs echo cancellation, or it will interrupt itself.

### 3. Small edits

- `voice.py`, `main()`: swap the `VoiceProcessingIO` import, and remove the `system_profiler` call, which only prints the speaker's name.
- `reason.py`, `Swap._servers`: `pgrep` doesn't exist on Windows. It only waits for memory to be freed, so returning `set()` is fine if you have memory to spare.

### 4. Your own assistant as the brain

`main()` builds it with `llm.OpenAICompatible(address, model)`. Change those for any OpenAI-compatible server. For anything else, pass an object with `reply(history)` that yields text as it's written. `history` is a list of `{"role", "content"}` messages. `main()` also makes one short test call at startup.

## Retune the timings

The settings were chosen with Apple's recognizer, on one person's speech and recorded test turns. Another recognizer is slower or faster with partial words, and you pause differently. Start with `speak_ms`, `timeout_ms` and `stop_ms` in `Config`, in `policy.py`. English only.

## Running it on a Mac

Needs an Apple Silicon Mac with a macOS version that has Apple's `SpeechTranscriber`, and Ollama.

```
ollama pull qwen2.5:1.5b
swiftc -O -parse-as-library stt.swift -o stt
python voice.py --phrase --fix listen,endings,thinking,check224
```

`--record` saves your microphone audio in `recordings/`. Git ignores that folder: keep it that way.

## Licenses

`vendor/` holds unmodified code from macvoice and the turn-1-mini model and runner, all Apache-2.0. Keep `vendor/LICENSE` and `vendor/NOTICE` with them.
