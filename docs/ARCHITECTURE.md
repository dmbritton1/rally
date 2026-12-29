# Architecture

How the assistant runs on a Mac. Colors show separate processes: blue is the Python app (`voice.py`), orange is the Swift speech recognition helper, green is Ollama. `audio_mac.py`, `vad.py` and `tts.py` are in `vendor/macvoice/`, and `p99_onnx_stream.py` is in `vendor/`.

```mermaid
%%{init: {"flowchart": {"subGraphTitleMargin": {"top": 4, "bottom": 26}}}}%%
flowchart TB
    mic["<b>Microphone</b><br/>Apple echo cancellation<br/>audio_mac.py"]
    stt["<b>Speech recognition</b><br/>Apple SpeechTranscriber<br/>stt.swift"]

    subgraph loop["Main loop: one thread, runs on every 32 ms of audio"]
        vad["<b>Is someone speaking?</b><br/>Silero VAD<br/>vad.py"]
        det["<b>Have they finished?</b><br/>turn-1-mini<br/>p99_onnx_stream.py"]
        rules["<b>Turn-taking rules</b><br/>policy.py<br/>optional: phrase_endpoint.py"]
    end

    side["<b>Interruption check</b><br/>overlap.py, own thread and<br/>own copy of stt.swift"]

    subgraph answer["Reply: new threads for each draft"]
        draft["<b>Draft the answer</b><br/>from your words and the<br/>recent conversation<br/>voice.py"]
        tts["<b>Turn it into speech</b><br/>Phonon<br/>tts.py"]
        hold["<b>Hold the audio</b><br/>until the rules say speak<br/>voice.py"]
    end

    llm["<b>Language model</b><br/>Ollama, qwen2.5:1.5b<br/>optional: Qwen3-1.7B<br/>for harder questions"]
    spk["<b>Speaker</b><br/>same audio engine<br/>audio_mac.py"]

    mic -->|audio| vad
    mic -->|audio| det
    mic -->|audio| stt
    vad -->|speech<br/>probability| rules
    det -->|end-of-turn<br/>score| rules
    stt <-->|"words / ask"| rules
    stt -->|your words| draft

    rules <-->|"audio / verdict"| side
    rules -->|draft<br/>discard| draft
    rules -->|speak<br/>stop| hold
    rules -->|lower<br/>restore<br/>stop| spk

    draft <-->|"prompt / answer"| llm
    draft -->|text, piece<br/>by piece| tts
    tts -->|audio| hold
    hold -->|audio| spk

    classDef python fill:#dbeafe,stroke:#2563eb,color:#0f172a
    classDef swift fill:#ffedd5,stroke:#ea580c,color:#0f172a
    classDef ollama fill:#dcfce7,stroke:#16a34a,color:#0f172a
    class mic,vad,det,rules,side,draft,tts,hold,spk python
    class stt swift
    class llm ollama
    style loop fill:transparent,stroke:#2563eb
    style answer fill:transparent,stroke:#2563eb
```

## What the rules can say

The arrows out of the turn-taking rules carry these actions. `Loop.act` in [voice.py](../voice.py) handles them all.

| Action | When | What happens |
|---|---|---|
| `draft` | You paused and may be finished | Starts writing an answer and its audio, silently |
| `discard` | You carried on talking | Drops the draft |
| `speak` | The rules decide your turn is over | Lets the held audio through to the speaker |
| `lower` | You made a sound during a reply | Turns the reply down to 25% volume |
| `ask` | You went quiet again | Asks the recognizer for its final words now |
| `restore` | You stayed quiet, and it was only an "mm-hmm" or a noise | Back to full volume |
| `stop` | You kept talking, or said something like "wait" | Cancels the reply and empties the speaker queue |

## Details the diagram leaves out

- **Early start.** When you begin talking, the app sends the conversation so far to the language model, so the draft only adds your new words.
- **Changed words.** If your words changed between `draft` and `speak`, the answer is drafted again.
- **Slow answers.** If no audio is ready 2 seconds after `speak`, it says "One moment."
- **Joining your words.** If you interrupt a reply that had barely started, [discourse.py](../discourse.py) decides whether you were finishing your sentence or asking something new.
- **Harder questions.** With `--reason`, [reason.py](../reason.py) sends questions with sums, rules or comparisons to a second Ollama model, and the app says "Let me work that out" if the answer isn't ready. Only one of the two models is loaded at a time.
- **If the end-of-turn model fails,** the rules use a plain 1-second silence timer.

Settings and timings are in `Config`, in [policy.py](../policy.py). The reasons behind the design are in [DESIGN.md](DESIGN.md).
