# Benchmarks

RALLY's scores were measured by this project on an M2 MacBook Air with 8 GB of memory. **They haven't been independently verified.** Other models' scores come from [Artificial Analysis](https://artificialanalysis.ai/speech-to-speech): totals read on 26 December 2026, and scores for each test read on 15 December 2026.

## Conversational Dynamics

Four tests drawn from [Full-Duplex-Bench](https://github.com/DanielLin94144/Full-Duplex-Bench), played through the whole assistant at live speed. The score is the plain average of the four.

| Test | Clips passed | RALLY | StepAudio 3 Realtime | GPT-Live-1 (Sol, low) | PersonaPlex | Raon SpeechChat |
|---|---|---|---|---|---|---|
| Doesn't cut in during a pause | 127 of 137 | 92.7% | 100.0% | 97.8% | 90.5% | 74.5% |
| Answers an interruption | 193 of 200 | 96.5% | 98.5% | 96.0% | 93.5% | 92.0% |
| Keeps going through "mm-hmm" | 96 of 98 | 98.0% | 98.0% | 96.9% | 87.8% | 91.8% |
| Takes its turn | 113 of 119 | 95.0% | 99.2% | 98.3% | 92.4% | 86.6% |
| **Average** | | **95.5%** | **98.9%** | **97.3%** | **91.0%** | **86.2%** |

Of the 40 other models with a score, 14 are above 95.5%. No open-weights model we found is.

**Setup:** 15 December 2026, everyday model only, with `--phrase --fix listen,endings,thinking,check224`. The turn-taking files (`policy.py`, `phrase_endpoint.py`, `overlap.py`, `playback.py` and `discourse.py`) were identical to the ones in this repository.

### All runs

| Run | Pause | Interruption | "Mm-hmm" | Takes its turn | Average |
|---|---|---|---|---|---|
| **15 December,** replies checked | 127 of 137 | 193 of 200 | 96 of 98 | 113 of 119 | **95.5%** |
| **17 December,** with `--reason`, replies checked | 128 of 137 | 194 of 200 | 96 of 98 | 113 of 119 | **95.8%** |
| **23 December,** automatic scoring only | 131 of 137 | 194 of 200 | 96 of 98 | 113 of 119 | **96.4%** |

The charts use the 15 December run. The 23 December score isn't comparable, because automatic scoring is more forgiving in two ways:

- **Pauses:** it forgives any sound shorter than a second. The checked runs forgive it only if it was also no more than two words.
- **Interruptions:** it counts any new answer. In the checked runs, an AI grader also read each answer to see whether it fit the question.

Scored automatically, the two checked runs would have averaged 96.8% and 96.9%. So 96.4% isn't an improvement, and 95.5% is the fairer number to quote.

### Read these before comparing

- **RALLY was refined using feedback from three of the four tests.** Its rules were improved after reviewing its mistakes on the pause, interruption and "mm-hmm" clips. The turn-taking clips were completely new to it, and it scored 95.0% on its first try.
- **The scoring isn't identical.** Artificial Analysis hasn't published its scoring code. Other reasonable choices would put the 15 December run anywhere from 92.7% to 96.1%.
- **Whether an interruption answer fits is a judgment.** If weak answers also counted as misses, the average would be 92.7%.
- **RALLY has no network delay.** Cloud models do.
- **The speaker was silent,** so RALLY never had to cope with its own echo.
- **Most clips are generated speech.** Only the turn-taking clips are real conversation.

These tests measure timing and whether an answer fits the question. They don't measure how good the answer is.

### Speed

Measured on the turn-taking clips on 23 December: half the replies started within 0.64 seconds of the person finishing, and 9 in 10 within 1.24 seconds. In 17 of the 113 passes, RALLY started before the person had finished, which the benchmark allows. Those count as zero delay.

## Big Bench Audio

[Big Bench Audio](https://huggingface.co/datasets/ArtificialAnalysis/big_bench_audio) has 1,000 spoken reasoning questions. RALLY heard all of them through the full voice loop on 18 and 19 December 2026. Nothing was tuned on this test.

| | Everyday model only | With `--reason` |
|---|---|---|
| **Correct** | **38.8%** | **43.0%** |
| Working out directions | 43.2% | 55.6% |
| Counting objects | 30.0% | 34.4% |
| Valid or invalid arguments | 42.8% | 46.8% |
| Who is lying | 39.2% | 35.2% |
| Half of first sounds within | 1.47 s | 1.59 s |
| Half of answers within | 1.48 s | 2.76 s |

The gain from `--reason` is 4.2 points, with a 95% interval of 0.5 to 7.8.

- **These scores are low.** Three of the four kinds have two possible answers, so guessing would get about 50%. RALLY falls below that partly because a missing or unclear answer counts as wrong.
- **Talking too soon costs points.** RALLY often started answering before a long question had ended. The same questions given as text scored 47.2% and 49.6%.
- **The other models work differently.** They take in speech and produce speech directly, while RALLY turns speech into text first. Their replies were also graded by a different method.

## Model sizes in the charts

RALLY's size counts its language model only: 1.5 billion parameters, or 3.2 billion for the two models used with `--reason`. Apple's speech recognizer and the voice aren't included. Other models' sizes come from their model cards or papers, or from the Hugging Face page counter where the chart says so.

## Data credit

The turn-taking clips use the [CANDOR Corpus](https://huggingface.co/datasets/betterup/candor-tabular) from BetterUp Labs, BetterUp, Inc. Reece, A., et al. (2023). "The CANDOR corpus: Insights from a large multimodal dataset of naturalistic conversation." *Science Advances*, 9(13), eadf3197. No benchmark audio is included in this repository.
