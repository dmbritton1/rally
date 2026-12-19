"""Local voice assistant with turn-taking. Run: python voice.py [--record] [--model NAME]
Audio and policy run on one thread that never waits; each reply is drafted and played on its own thread."""
import argparse, itertools, json, queue, re, signal, subprocess, sys, threading, time
from pathlib import Path
import numpy as np
P = Path(__file__).parent; sys.path.insert(0, str(P / "vendor"))
from macvoice import llm, tts as tts_mod
from macvoice.vad import CHUNK, SileroVAD
from p99_onnx_stream import Turn1MiniOnnx
from overlap import PrefixListener, hint
from playback import attack
from discourse import independent
from policy import Config, Policy, hush, kind, resumes, told_to_stop, unfinished
# A short, self-contained opening lets synthesis start at a real boundary.
BRIEF = (" Start with a direct answer in three to six words."
         " Follow with two specific, helpful sentences. Answer the latest request."
         " Never invent facts or claim actions you cannot perform.")
BASE_PROMPT = llm.SYSTEM_PROMPT

def configure_speech(brief):
    llm.SYSTEM_PROMPT = BASE_PROMPT + (BRIEF if brief else "")

FIXES = ("endings", "thinking", "volume", "check224", "listen")   # separately switchable, all off by default: voice.py --fix endings,volume   or --fix all
def chosen(text):
    """"volume,endings" -> the set of fixes to turn on."""
    on = {x.strip() for x in text.split(",") if x.strip()}; on = set(FIXES) if on == {"all"} else on
    if on - set(FIXES): raise ValueError(f"unknown fix {sorted(on - set(FIXES))}, choose from {FIXES}")
    return frozenset(on)

SR, DB = 16000, 0.25                                    # DB: volume while you talk over the reply
norm = lambda s: re.findall(r"[a-z0-9']+", s.lower())

def pieces(tokens):
    """Text to speak, piece by piece. The first piece may be a clause, so speech can start sooner; the rest are sentences."""
    it, buf = iter(tokens), ""
    for tok in it:
        buf += tok
        for m in re.finditer(r"[,;:.!?]\s", buf):
            head = buf[:m.end()].strip()
            if len(head.split()) >= 3 and not head.lower().endswith(llm._ABBREVIATIONS):
                yield head; yield from llm.sentences(itertools.chain([buf[m.end():]], it)); return
    if buf.strip(): yield buf.strip()

def best(final, partial, forced):
    """A final can lose words it already showed: "." , "in the m." for "In the mornings." (when forced), or only the last few words. Keep the fuller one."""
    f, p = norm(final), norm(partial); tail = len(f) < len(p) and p[len(p) - len(f):] == f      # an ordinary shorter final covers the start, and the rest follows
    return re.sub(r"^[^\w]+", "", partial if tail or (forced and len("".join(f)) < len("".join(p))) else final)

def window(history):
    """Recent messages for the model. Drops old ones 8 at a time: a window that slides every turn makes it re-read everything."""
    k = max(0, len(history) - 12); return history[-(-k // 8) * 8:]

class STT:
    """The Swift helper. text() is everything heard since the last clear()."""
    def __init__(self, on_words): self.on_words, self.lock = on_words, threading.Lock(); self._start()
    def _start(self):
        self.final = self.partial = ""; self.start = self.sent = self.settled = self.asked = self.mark = 0.0; self.ready = threading.Event()
        self.p = subprocess.Popen([str(P / "stt")], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        threading.Thread(target=self._read, args=(self.p,), daemon=True).start()
    def _read(self, p):
        for line in p.stdout:
            e = json.loads(line)
            if "text" in e:
                with self.lock:
                    if e["end"] < self.mark + .3: continue         # words from before the last clear(). Not "start": a segment can open in the silence before it
                    if e["final"]:
                        self.final += " " + best(e["text"], self.partial, self.start < self.asked - .15); self.partial = ""
                    else: self.partial, self.start = e["text"], e["start"]
                self.on_words(self.text())
            elif e.get("finalized"): self.settled = e["fed"]
            elif e.get("ready"): self.ready.set()
    def feed(self, chunk):
        try: self.p.stdin.write((np.clip(chunk, -1, 1) * 32767).astype("<i2").tobytes()); self.p.stdin.flush(); self.sent += len(chunk) / SR
        except (BrokenPipeError, ValueError): self._start()          # it died: start another, keep listening
    def text(self):
        with self.lock: return (self.final + " " + self.partial).strip()
    def clear(self):
        """Forget everything heard so far, including words still on their way."""
        with self.lock: self.final = self.partial = ""; self.mark = self.sent
        if self.settled < self.mark - .1: self.ask()
    def ask(self):
        """Request final words now; they arrive through on_words. Returns how much audio they must cover."""
        if self.ready.is_set() and self.p.poll() is None: self.asked = self.sent; self.p.send_signal(signal.SIGUSR1)
        return self.sent - 0.1
    def settle(self, wait=0.6):
        """The final words of everything heard so far, or the best available after `wait` seconds."""
        need, end = self.ask(), time.monotonic() + wait
        while (self.settled < need or self.partial) and time.monotonic() < end: time.sleep(0.005)
        return self.text()
    def close(self):
        if getattr(self, "side", None):
            self.side.close()
            self.side = None
        if not self.p.stdin.closed:
            self.p.stdin.close()
        self.p.wait(5)

class Reply:
    """One drafted answer. Nothing reaches the speaker until commit is set; cancel drops it at any point."""
    def __init__(self, version): self.gate = threading.Lock(); self.resumed = 0; self.version = version; self.commit, self.cancel = threading.Event(), threading.Event(); self.user = ""; self.said = []; self.first = None; self.marks = {}; self.script = None

class Loop:
    def __init__(self, out, brain, voice, cfg=None, log=print, *, phrase=False, fixes=()):
        self.fixes, self.full = frozenset(fixes), False   # full: back at full volume although you are still making a sound
        self.out, self.brain, self.voice, self.log = out, brain, voice, log
        self.policy, self.vad = Policy(cfg), SileroVAD(); self.det = Turn1MiniOnnx(str(P / "vendor/turn-1-mini.step.onnx"))
        self.phrase = phrase
        if phrase:
            from phrase_endpoint import Phrase
            self.policy = Phrase(cfg or Config(collision_ms=96), fixes=self.fixes)
            self.recent_audio = np.zeros(SR, dtype=np.float32)
            self.last_input = None
        self.waiting = None                              # the rule and the wait last written to the log
        self.words = queue.Queue(); self.stt = STT(self.words.put); self.stt.ready.wait(30)
        self.history, self.version, self.reply, self.events = [], 0, None, []
        side = STT(lambda *_: None)
        if side.ready.wait(5):
            self.stt.side = PrefixListener(side, factory=lambda: STT(lambda *_: None), checks=(128, 224, 352, 736) if "check224" in self.fixes else (128, 352, 736), gap=.02 if "listen" in self.fixes else 0)
        else:
            side.close()
            self.stt.side = None
            self.log("Using the main recognizer alone for interruptions.")
        self.cut = []                                    # what was left to say when you stopped it
        self.pending = ""                                # your words from a turn the assistant answered too soon
        self.holding = np.concatenate(list(voice.stream("One moment.")))
        self.slow = getattr(brain, "slow", None)         # with --reason: does this question need working out first?
        if self.slow: self.working = np.concatenate(list(attack(voice.stream("Let me work that out."), voice.sample_rate)))
    def note(self, name, **k): self.events.append(dict(t=time.monotonic(), event=name, **k))

    def feed(self, chunk):
        """One 32 ms chunk of microphone audio. Must never block."""
        self.stt.feed(chunk)
        try: self.det.push(chunk); score = self.det.last
        except Exception: score = None                   # detector down: the policy falls back to a silence timer
        said = self.stt.text(); self.policy.unfinished, self.policy.told = unfinished(said), told_to_stop(said)
        p = self.policy
        vad = self.vad(chunk)
        if p.replying and self._resumed(vad):
            return
        if self.phrase:
            self.recent_audio[:-CHUNK] = self.recent_audio[CHUNK:]
            self.recent_audio[-CHUNK:] = chunk
            if not p.replying:
                if p.speech and vad < p.c.vad_off and p.open:
                    p.offset(self.recent_audio)
                question = self.history[-1]["content"] if self.history and self.history[-1]["role"] == "assistant" else ""
                if self.last_input != (question, said):
                    p.language(question, said)
                    self.last_input = question, said
            else:
                self.last_input = None
        was, since = p.open, p.since_reply
        # Guard only against acoustic echo. While generation is pending the
        # primary words belong to the original request, not a new interruption.
        pending_audio = p.replying and self.reply is not None and self.reply.first is None
        acts = [] if pending_audio else p.push(vad, score)
        why = self._why(acts, since)
        while not self.words.empty():
            w = self.words.get_nowait()
            if not pending_audio and p.replying:
                new = p.words(w); acts += new
                if new: why = dict(rule="words")
        if self.stt.side:
            result = self.stt.side.push(chunk, self.policy)
            for check in self.stt.side.log: self.note("prefix", **check)
            self.stt.side.log.clear()
            if result:
                ms, prefix = result
                new = hint(self.policy, ms, prefix); acts += new
                if new: why = dict(rule=f"word check {ms}")
        for a in acts: self.act(a, **(why if a in ("speak", "stop") else {}))
        if "volume" in self.fixes and p.replying and p.lowered and not self.full and kind(p.heard) == "backchannel":
            self.full = True; self.out.volume(1.0); self.note("louder")     # volume only: the rules still count this as talking over, so a real interruption still stops it
        if self.policy.replying and self.reply and self.reply.cancel.is_set() and not self.out.busy:
            talking = self.policy.lowered; self.policy.reply_finished(); self.out.volume(1.0); self.reply = None; self.note("idle")
            if not talking: self.stt.clear(); self.det.reset()      # otherwise these already hold the start of your turn
        if self.policy.open and not was: threading.Thread(target=self._warm, daemon=True).start()    # after act(), which may add to the history

    def _why(self, acts, since):
        """For the log only: what made the rules speak or stop. A change in what it is waiting for is noted here."""
        p = self.policy; now = getattr(p, "why", {})
        if "stop" in acts:
            return dict(rule="collision" if p.c.collision_ms and since < p.c.echo_guard_ms else "talked on" if p.speech else "other words")
        if "speak" in acts: self.waiting = None; return now
        key = (now["rule"], now["need"]) if now and not p.replying else None
        if key and key != self.waiting: self.note("wait", **now)
        self.waiting = key
        return {}

    def _resumed(self, vad):
        """A decision is reversible until the first chunk enters playback."""
        r = self.reply
        if r is None or r.first is not None or r.cancel.is_set():
            return False
        r.resumed = r.resumed + CHUNK if vad >= self.policy.c.vad_on else 0
        if r.resumed < 2 * CHUNK:
            return False
        with r.gate:
            if r.first is not None or r.cancel.is_set():
                return False
            r.cancel.set()
        # No audio left the speaker, so the original transcript is still open.
        p = self.policy
        p.replying = False
        p._clear()
        p.open = p.speech = True
        p.voiced = p.c.min_voiced_ms
        self.reply = None
        self.last_input = None
        self.note("withdraw")
        return True

    def _play(self, r, chunk, holding=False):
        if r.first is None:
            with r.gate:
                if r.cancel.is_set():
                    return False
                r.first = time.monotonic()
            if not r.script and self.pending:
                self.turn(r.chosen)
            self.stt.clear()
            self.pending = ""
            self.cut = []
            self.note("holding" if holding else "audio", since_commit=r.first-r.marks["commit"])
        if r.cancel.is_set():
            return False
        self.out.write(chunk)
        return True

    def _warm(self):
        """You started talking: have the model read the conversation so far, so the draft only adds your new words."""
        try: g = self.brain.reply(window(self.history) + [dict(role="user", content="")]); next(g, None); g.close()
        except Exception: pass                            # only a head start; the draft reports real failures

    def act(self, a, **why):
        self.note(a, **why); r = self.reply
        if a == "draft":
            self.version += 1; self.reply = Reply(self.version)
            # Finishing the words early costs accuracy if you go on talking, so only do it when you seem done.
            self.reply.sure = self.policy.replying or self.policy.best > self.policy.c.draft_score
            threading.Thread(target=self._reply, args=(self.reply,), daemon=True).start()
        elif a == "discard": r.cancel.set()
        elif a == "speak": r.marks["commit"] = time.monotonic(); r.commit.set()
        elif a == "lower": self.full = False; self.out.volume(DB)
        elif a == "ask": self.stt.ask()
        elif a == "restore": self.out.volume(1.0); self.stt.clear()
        elif a == "stop":
            r.cancel.set(); self.out.stop(); self.out.volume(1.0); played = time.monotonic() - r.first if r.first else 0.0
            heard = " ".join(s for s, at in r.said if at < played)
            self.cut = [s for (s, _), (_, end) in zip(r.said, r.said[1:] + [("", 1e9)]) if end > played]
            if played < 1.5 or self.policy.early: self.pending = r.user; self.note("rejoin")     # it barely started: treat it as a wrong start and join your words
            else: self.history += [dict(role="user", content=r.user), dict(role="assistant", content=heard + " ...")]
            self.log(f"      (stopped after {played:.1f}s)")

    def turn(self, text, *, preview=False):
        """Merge a continuation. A redirected question starts a new user message."""
        if independent(self.pending, text):
            # A speculative transcript may change or be discarded. Only a
            # committed request may move the interrupted turn into history.
            if not preview:
                self.history += [dict(role="user", content=self.pending),
                                 dict(role="assistant", content="...")]
                self.pending = ""
            return text
        return " ".join(x for x in (self.pending, text) if x)

    def _reply(self, r):
        dead = r.cancel.is_set
        try:
            text = self.stt.settle() if r.sure else self.stt.text(); r.marks["words"] = time.monotonic()
            if dead(): return
            r.user = self.turn(text, preview=True)
            if self.cut and not self.pending and resumes(text): r.script, r.user = self.cut, ""
            chunks = queue.Queue(); threading.Thread(target=self._draft, args=(r, r.user, chunks, window(self.history)), daemon=True).start()
            while not r.commit.wait(0.01):
                if dead(): return
            if dead(): return
            now = self.stt.text()                         # words that arrived after the draft started
            chosen = now if norm(now) != norm(text) else text
            committed = "" if r.script else self.turn(chosen, preview=True)
            r.chosen = chosen
            if committed != r.user:
                self.note("redraft"); r.user = committed; r.said = []; [r.marks.pop(k, None) for k in ("token", "clause", "draft")]; chunks = queue.Queue()
                threading.Thread(target=self._draft, args=(r, r.user, chunks, window(self.history)), daemon=True).start()
            held = False; slow = not r.script and self.slow and self.slow(r.user, window(self.history))
            if hush(r.user):
                self.turn(chosen)
                self.stt.clear()
                self.pending = ""
                self.cut = []
                self.log(f"you : {r.user}   (quiet)")
                return
            if r.script: self.log("      (carrying on)"); self.note("resume")
            elif not norm(r.user): return                 # a noise, not words
            else: self.log(f"you : {r.user}")
            while not dead():
                try: c = chunks.get(timeout=0.05 if held else 0.4 if slow else 2.0)
                except queue.Empty:
                    if not held and r.first is None: held = True; self._play(r, self.working if slow else self.holding, holding=True)
                    continue
                if c is None: break
                if not self._play(r, c): return
            while self.out.busy and not dead(): time.sleep(0.01)
            if not dead():
                said = " ".join(s for s, _ in r.said)
                if r.script: self.history[-1]["content"] = self.history[-1]["content"].removesuffix(" ...") + " " + said; return
                self.history += [dict(role="user", content=r.user), dict(role="assistant", content=said)]; self.log(f"bot : {said}")
        except Exception as e: self.log(f"      (reply failed: {e!r})")
        finally: r.cancel.set()                           # also tells the drafting thread to close its connection

    def _draft(self, r, user, chunks, history):
        at = 0.0; stream = None
        try:
            if not r.script:
                if not norm(user) or hush(user): return
                stream = self.brain.reply(history + [dict(role="user", content=user)])
            def timed_tokens():
                for token in stream:
                    if r.cancel.is_set() or user != r.user:
                        return
                    r.marks.setdefault("token", time.monotonic())
                    yield token

            for s in r.script or pieces(timed_tokens()):
                r.marks.setdefault("clause", time.monotonic())
                if r.cancel.is_set() or user != r.user: return
                r.said.append((s, at))
                audio = self.voice.stream(s)
                for c in (attack(audio, self.voice.sample_rate) if not at else audio):
                    if r.cancel.is_set() or user != r.user: return
                    r.marks.setdefault("draft", time.monotonic()); at += len(c) / self.voice.sample_rate; chunks.put(c)
        except Exception as e:
            self.log(f"      (language model: {e})"); msg = "Sorry, I couldn't get an answer."; r.said.append((msg, at)); [chunks.put(c) for c in self.voice.stream(msg)]
        finally:
            if stream is not None: stream.close()
            chunks.put(None)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model", default="qwen2.5:1.5b"); ap.add_argument("--record", action="store_true", help="save your microphone audio and the decisions in recordings/")
    ap.add_argument("--phrase", action="store_true", help="Experimental cadence and phrase endpoint detector")
    ap.add_argument("--brief", action="store_true", help="Short answers: first sound slightly sooner, but replies often end before you can interrupt")
    ap.add_argument("--fix", type=chosen, default=frozenset(), metavar="NAMES", help="turn on fixes, by comma: " + ", ".join(FIXES) + ", or all. endings and thinking need --phrase")
    ap.add_argument("--reason", action="store_true", help="Experimental: work out questions with sums, rules or comparisons step by step first, with a second model. About 3 seconds slower on those, the same on everything else")
    a = ap.parse_args()
    if a.fix & {"endings", "thinking"} and not a.phrase: ap.error("endings and thinking need --phrase")
    configure_speech(a.brief)
    from macvoice.audio_mac import VoiceProcessingIO
    class Out(VoiceProcessingIO):
        def volume(self, v): self.player.setVolume_(v)
    dev = json.loads(subprocess.run(["system_profiler", "-json", "SPAudioDataType"], capture_output=True, text=True).stdout)["SPAudioDataType"][0]["_items"]
    speaker = next((d["_name"] for d in dev if "coreaudio_default_audio_output_device" in d), "?"); print("sound plays through:", speaker)
    print("loading..."); voice = tts_mod.load(); brain = llm.OpenAICompatible("http://localhost:11434/v1", a.model)
    try: next(brain.reply([dict(role="user", content="Hi")]), None)
    except OSError as e: sys.exit(f"Ollama isn't answering, or {a.model} isn't installed: {e}")
    if a.reason:
        import reason
        if reason.MODEL not in brain.models(): sys.exit(f"--reason needs a second model (1.1 GB). Get it with: ollama pull {reason.MODEL}")
        brain = reason.Thinker(brain)
    io = Out(voice.sample_rate); loop = Loop(io, brain, voice, phrase=a.phrase, fixes=a.fix); mic = queue.Queue(); rec = []
    t0 = time.monotonic(); io.start(mic.put); print("Listening. Talk normally, and talk over it to interrupt.\nPress Enter when it gets something wrong (you can type a few words first). Ctrl-C to quit.")
    def marks():
        for line in sys.stdin: loop.note("mark", text=line.strip()); print("      (noted)")
    threading.Thread(target=marks, daemon=True).start(); heard = 0.0; n = 0
    try:
        while True:
            c = mic.get(); loop.feed(c); n += 1; heard = max(heard, float(np.abs(c).max()))
            if n == 160 and heard == 0.0: print("No sound from the microphone. Allow it for this app in System Settings > Privacy & Security > Microphone, then start again.")
            if a.record: rec.append(c)
    except KeyboardInterrupt: pass
    finally:
        io.close(); loop.stt.close()
        if a.record and rec:
            from macvoice.audio import write_wav
            d = P / "recordings"; d.mkdir(exist_ok=True); n = time.strftime("%Y%m%d-%H%M%S"); write_wav(d / f"{n}.wav", np.concatenate(rec), SR)
            (d / f"{n}.json").write_text(json.dumps(dict(output=speaker, events=[{**e, "t": e["t"] - t0} for e in loop.events], history=loop.history), indent=1)); print(f"saved recordings/{n}.wav and .json")
if __name__ == "__main__": main()
