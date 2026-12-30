<div align="center">

<img src="assets/rally-logo.png" alt="RALLY logo" width="112">

# RALLY

**A voice assistant that knows when it's your turn.**

It waits while you think, answers when you've finished, and stops when you talk over it.<br>Everything runs on your Mac.

![macOS 26+](https://img.shields.io/badge/macOS-26%2B-00B894) ![Apple Silicon](https://img.shields.io/badge/Apple_Silicon-required-00B894) ![Python 3.12](https://img.shields.io/badge/Python-3.12-00B894) ![Runs offline](https://img.shields.io/badge/runs-offline-00B894) [![License: Apache 2.0](https://img.shields.io/badge/license-Apache_2.0-00B894)](LICENSE)

[Quick start](#quick-start) · [Results](#results) · [How it works](#how-it-works) · [Options](#options) · [Limitations](#limitations) · [Docs](#documentation)

</div>

## Overview

Most voice assistants wait for silence, then talk. Pause to think and they cut you off. RALLY listens to how you're speaking and what you've said so far, and decides from both.

- **Waits for you.** A small audio model scores whether you've finished, and a set of rules weighs that score against your words and the length of the pause.
- **Answers quickly.** It drafts the reply during your pause and holds it until your turn is over. In the turn-taking benchmark, half the replies started within 0.64 seconds.
- **Handles interruptions.** Say "stop" or start a new question and it goes quiet. Say "mm-hmm" and it carries on.
- **Stays on your Mac.** Speech recognition, language model and voice all run locally. After the first setup it works with no internet connection.
- **Runs on a small machine.** It was built and tested on an M2 MacBook Air with 8 GB of memory, and uses about 2 GB at its peak.

## Results

RALLY scores **95.5%** on Conversational Dynamics, a four-part test of turn-taking drawn from Full-Duplex-Bench. That's close to the leading closed models, from an everyday language model of 1.5 billion parameters.

<img src="assets/2_conversational_dynamics.png" alt="Bar chart of Conversational Dynamics scores for open-weights models. RALLY 95.5%, PersonaPlex 91.0%, Raon SpeechChat 86.2%, FLM-Audio 62.0%, Moshi 61.0%." width="100%">

| Test | RALLY | GPT-Live-1 (Sol, low) | PersonaPlex 7B |
|---|---|---|---|
| Doesn't cut in during a pause | 92.7% | 97.8% | 90.5% |
| Answers an interruption | 96.5% | 96.0% | 93.5% |
| Keeps going through "mm-hmm" | 98.0% | 96.9% | 87.8% |
| Takes its turn | 95.0% | 98.3% | 92.4% |
| **Average** | **95.5%** | **97.3%** | **91.0%** |

The chart shows open-weights models only.

RALLY was refined using feedback from three of these tests. The fourth, turn-taking, was completely new to it, and it scored 95.0% on its first try. We measured RALLY's scores ourselves, and they haven't been independently verified. The other models' scores come from [Artificial Analysis](https://artificialanalysis.ai/speech-to-speech), read in December 2026, and its scoring isn't identical to ours. [BENCHMARKS.md](docs/BENCHMARKS.md) has the details.

### Size and conversation

<img src="assets/1_size_vs_conversation.png" alt="Scatter chart of model size against Conversational Dynamics score. RALLY is plotted at 95.5 and 1.5 billion parameters, above five larger open models." width="100%">

RALLY's size counts its language model only. Apple doesn't publish a size for its speech recognizer, and the small voice model isn't counted.

### Spoken reasoning

This is RALLY's weak side. On Big Bench Audio it answers 38.8% of questions correctly, or 43.0% with `--reason`. That beats several larger open models but trails every closed model with a published score.

<img src="assets/4_spoken_reasoning.png" alt="Bar chart of Big Bench Audio accuracy. Ming-3.0-audio-flash 99.8%, Raon SpeechChat 57.5%, RALLY with reasoning 43.0%, RALLY everyday 38.8%, Freeze-Omni 33.4%, Nemotron Voicechat 27.0%, PersonaPlex 19.1%, FLM-Audio 16.0%." width="100%">

<details>
<summary><b>Conversation and reasoning together, with closed models</b></summary>
<br>
<img src="assets/3_conversation_vs_reasoning.png" alt="Scatter chart of Big Bench Audio accuracy against Conversational Dynamics. RALLY sits at the top left: conversation close to leading closed models, reasoning well below them." width="100%">
</details>

## Quick start

### You need

- A Mac with Apple Silicon and macOS 26 or later
- About 2 GB of free disk space, or 3 GB with the reasoning model
- Apple's command line tools: `xcode-select --install`
- [Ollama](https://ollama.com/download), installed and open
- [uv](https://docs.astral.sh/uv/), which sets up Python 3.12 for you

### Install

```bash
git clone https://github.com/dmbritton1/rally.git
cd rally

# Python packages
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt

# Speech recognition helper
swiftc -O -parse-as-library stt.swift -o stt

# Language model, about 1 GB
ollama pull qwen2.5:1.5b
```

### Run

```bash
python voice.py --phrase --fix listen,endings,thinking,check224
```

These are the settings used for the results above. The first start downloads the voice and a small speech detector, and macOS asks for microphone access. When you see **Listening**, start talking. Press Ctrl-C to quit.

### Try this

1. Ask a question, and stop to think halfway through. It should wait.
2. Say "mm-hmm" while it's talking. It should carry on.
3. Say "stop", or ask something new while it's talking. It should go quiet.

### Harder questions

A second model can work out questions with sums, rules or comparisons before answering. Download it once (1.1 GB), then add `--reason`:

```bash
ollama pull hf.co/unsloth/Qwen3-1.7B-GGUF:Q4_K_M
python voice.py --phrase --fix listen,endings,thinking,check224 --reason
```

It says "Let me work that out" when it needs a moment. Those answers take about 2 to 3 seconds longer.

## How it works

```mermaid
flowchart TB
    mic["Microphone"] --> listen["<b>Listen</b><br/>speech detection,<br/>end-of-turn score,<br/>your words"]
    listen --> rules["<b>Decide</b><br/>turn-taking rules"]
    rules -->|you paused| draft["<b>Draft</b><br/>answer and audio,<br/>kept silent"]
    draft -->|your turn is over| spk["Speaker"]
    rules -->|you interrupt| spk

    classDef box fill:#d5f5ec,stroke:#00B894,color:#0f172a
    class mic,listen,rules,draft,spk box
```

The rules run every 32 ms. When you pause, they start a silent draft. If you carry on talking, the draft is thrown away. If your turn is over, it plays. While RALLY is speaking, the same rules lower its voice as soon as they hear you, then decide whether to stop or carry on.

| Part | What it uses |
|---|---|
| Speech detection | [Silero VAD](https://github.com/snakers4/silero-vad) |
| End-of-turn score | [turn-1-mini](https://huggingface.co/p99lab/turn-1-mini) |
| Speech recognition | Apple SpeechTranscriber |
| Language model | Qwen2.5 1.5B through Ollama, plus Qwen3 1.7B with `--reason` |
| Voice | [Phonon 31M](https://huggingface.co/gradium/phonon-31m-en) |
| Echo cancellation | Apple voice processing |

[ARCHITECTURE.md](docs/ARCHITECTURE.md) has the full diagram.

## Options

| Option | What it does |
|---|---|
| `--phrase` | Also uses rhythm, pitch and wording to judge whether you've finished |
| `--fix NAMES` | Turns on the improvements below, separated by commas, or `all` |
| `--reason` | Works out harder questions with a second model |
| `--model NAME` | Uses another Ollama model for everyday answers |
| `--brief` | Shorter answers. They often end before you can interrupt |
| `--record` | Saves your microphone audio and its decisions in `recordings/`. Git ignores that folder |

| Name for `--fix` | What it does |
|---|---|
| `listen` | Gives the interruption check a moment to hear your words |
| `check224` | Adds an earlier interruption check, 224 ms into your speech |
| `endings` | Recognizes finished questions that end in words like "into" or "like". Needs `--phrase` |
| `thinking` | Waits longer after "let me think". Needs `--phrase` |
| `volume` | Returns to full volume while you say "mm-hmm" |

Every timing is in `Config`, at the top of [policy.py](policy.py). To be cut off less often, raise `speak_ms` and `timeout_ms`. With `--phrase`, most waiting times are set in `Phrase.rule` in [phrase_endpoint.py](phrase_endpoint.py) instead.

## Use the turn-taking in your own app

Already have a voice assistant? Keep its microphone, speech recognition and voice, and let RALLY decide when it talks.

For every 32 ms of audio, the rules tell your assistant what to do, such as draft a reply, say it, lower its voice or stop. They're plain Python, with no audio, threads or clock:

```python
import sys; sys.path.insert(0, "vendor")
from macvoice.vad import SileroVAD
from p99_onnx_stream import Turn1MiniOnnx
from policy import Policy

vad = SileroVAD()
detector = Turn1MiniOnnx("vendor/turn-1-mini.step.onnx")
policy = Policy()

def on_audio(chunk):  # 512 samples, 16 kHz, mono, float32
    detector.push(chunk)
    for action in policy.push(vad(chunk), detector.last):
        print(action)  # draft, discard, speak, lower, ask, restore or stop
```

Call `policy.reply_finished()` when your reply ends.

For instructions on passing in recognized words, using other language models, and adapting it to Windows, see [PORTING.md](docs/PORTING.md).

## Limitations

- **English only,** and only on Apple Silicon Macs for now.
- **Small language models.** Expect wrong facts and weak reasoning. Don't rely on its answers for anything important.
- **Long pauses can still trip it up,** especially over about 2.5 seconds.
- **Tuned on few voices.** The timings come from one person's speech and recorded test clips, so you may need to adjust them.
- **Lightly tested on open speakers.** It didn't interrupt itself in a five-minute test on MacBook Air speakers. If it does for you, use headphones.

## Troubleshooting

| Problem | Try |
|---|---|
| "Ollama isn't answering" | Open the Ollama app, then run `ollama pull qwen2.5:1.5b` |
| "No sound from the microphone" | Allow your terminal in System Settings > Privacy & Security > Microphone, then start again |
| `No such file or directory: '.../stt'` | Build the helper: `swiftc -O -parse-as-library stt.swift -o stt` |
| `swiftc` can't find `SpeechTranscriber` | Update to macOS 26 and the latest command line tools |
| Often says "One moment" | Close other heavy apps. The language model is running slowly |

## Documentation

| Page | What's in it |
|---|---|
| [ARCHITECTURE.md](docs/ARCHITECTURE.md) | Full diagram, and what each action does |
| [BENCHMARKS.md](docs/BENCHMARKS.md) | Scores, methods and caveats |
| [DESIGN.md](docs/DESIGN.md) | Early design notes and the reasons behind them |
| [PORTING.md](docs/PORTING.md) | Moving RALLY to Windows or into another assistant |

To check your setup, run the tests. They need no microphone, Ollama or voice:

```bash
python policy.py && python reason.py && python test_voice.py && python test_fixes.py
```

## Acknowledgments

RALLY builds on [macvoice](https://github.com/johnrobinsn/macvoice) by John Robinson (audio, voice and model client), [turn-1-mini](https://huggingface.co/p99lab/turn-1-mini) by p99lab, [Phonon](https://huggingface.co/gradium/phonon-31m-en) by Gradium, and [Silero VAD](https://github.com/snakers4/silero-vad). It was tested with [Full-Duplex-Bench](https://github.com/DanielLin94144/Full-Duplex-Bench) and [Big Bench Audio](https://huggingface.co/datasets/ArtificialAnalysis/big_bench_audio). Logos in the charts belong to their owners.

## License

RALLY is released under the [Apache License 2.0](LICENSE).

The code and model in `vendor/` are other people's work, also under Apache-2.0. Keep [vendor/LICENSE](vendor/LICENSE) and [vendor/NOTICE](vendor/NOTICE) with them. Company and model logos in the charts aren't covered by this license.
