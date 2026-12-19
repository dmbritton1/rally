"""Logic checks for the switchable fixes. No models, audio devices or timing. Run: python test_fixes.py [NAME ...]"""
import queue, sys, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
P = Path(__file__).parent
from overlap import PrefixListener
from phrase_endpoint import Phrase
from policy import Config
from voice import Loop, Reply

def phrase(text, scores, question="", speech_ms=960, **k):
    """Say something, then stay quiet with these detector scores (one per 32 ms). -> (policy, ms of quiet when it spoke or None)"""
    p = Phrase(Config(), **k)
    for _ in range(speech_ms // 32): p.push(.9, 0.)
    p.language(question, text)
    for i, s in enumerate(scores):
        if "speak" in p.push(0., s): return p, (i + 1) * 32
    return p, None

class Decoder:
    """A recognizer that answers from a script."""
    def __init__(self, *answers): self.answers = list(answers)
    def feed(self, x): pass
    def settle(self, t): return self.answers.pop(0) if self.answers else ""
    def clear(self): pass
    def close(self): pass
def overlapping(listener, chunks):
    """Talk over a reply for this many chunks, giving the worker time to answer each check."""
    got = []
    for _ in range(3): listener.push(np.zeros(512, np.float32), SimpleNamespace(replying=True, over=0))
    for i in range(chunks):
        got.append(listener.push(np.zeros(512, np.float32), SimpleNamespace(replying=True, over=32 * (i + 1)))); time.sleep(.004)
    return [x for x in got if x]

class Out:
    busy = False
    def __init__(self): self.did = []
    def volume(self, v): self.did.append(("volume", v))
    def stop(self): self.did.append("stop")
def loop(side=(), said="", fixes=()):
    """The real Loop.feed and policy, with the voice detector, recognizers and speaker scripted. -> (loop, feed(voice probability))"""
    l = Loop.__new__(Loop); l.fixes = frozenset(fixes); l.out = Out(); l.log = lambda *_: None
    l.policy = Phrase(Config()); l.phrase = True; l.recent_audio = np.zeros(16000, np.float32); l.last_input = None; l.waiting = None; l.full = False
    l.history, l.events, l.cut, l.pending, l.version = [], [], [], "", 0
    l.det = SimpleNamespace(push=lambda c: None, last=0.); l.words = queue.Queue(); side = dict(side); l.ticks = 0
    def push(chunk, policy):
        l.ticks += policy.replying and policy.over > 0
        return (l.ticks * 32, side.pop(l.ticks * 32)) if l.ticks * 32 in side else None
    l.stt = SimpleNamespace(feed=lambda c: None, text=lambda: said, clear=lambda: l.out.did.append("clear"), ask=lambda: None, side=SimpleNamespace(push=push, log=[]))
    l.reply = r = Reply(1); r.user = "Tell me about tea"; r.first = time.monotonic() - 5; r.said = [("Tea is a drink.", 0.)]
    l.policy.replying = True; l.policy.since_reply = 5000
    def feed(v, n=1):
        for _ in range(n): l.vad = lambda c: v; l.feed(np.zeros(512, np.float32))
    return l, feed

def reasons():
    """Every decision to speak says which rule fired and after how much quiet."""
    p, ms = phrase("What should I feed my dog", [.5] * 60); assert ms == 224 and p.why["rule"] == "direct" and p.why["need"] == 224 and p.why["quiet"] == 224, p.why
    p, ms = phrase("I went to the", [0.] * 130); assert ms == 4000 and p.why["rule"] == "hanging", p.why
    p, ms = phrase("Blue ones", [.06] * 100); assert p.why["rule"] == "ordinary" and p.why["need"] == 2500 and p.why["peak"] == .06, p.why
    p, ms = phrase("Blue ones", [None] * 40); assert ms and p.why["rule"] == "detector down", p.why

def waits():
    """While you are quiet, the events say what it is waiting for, once per change and not every chunk."""
    l, feed = loop(said="Blue ones"); l.policy.replying = False; l.reply = None; l._warm = lambda: None; l.act = lambda a, **k: l.note(a, **k)
    feed(.9, 30); l.det.last = .06; feed(0., 20)
    w = [e for e in l.events if e["event"] == "wait"]; assert [x["need"] for x in w] == [2500] and w[0]["rule"] == "ordinary", w
    l.det.last = .12; feed(0., 5); assert len([e for e in l.events if e["event"] == "wait"]) == 1          # still 2500: nothing new to say
    l.det.last = .3; feed(0.)
    s = next(e for e in l.events if e["event"] == "speak"); assert s["rule"] == "ordinary" and s["need"] == 608 and s["peak"] == .3, s

def stop_reasons():
    """Every stop says what caused it."""
    why = lambda l: next(e["rule"] for e in l.events if e["event"] == "stop")
    l, feed = loop(side={128: "Can we"}); feed(.9, 12); assert why(l) == "word check 128", l.events
    l, feed = loop(); feed(.9, 40); assert why(l) == "talked on", l.events
    l, feed = loop(); feed(.9, 5); l.words.put("stop"); feed(.9); assert why(l) == "words", l.events
    l, feed = loop(); feed(.9, 5); l.policy.heard = "Tokyo"; feed(0., 12); assert why(l) == "other words", l.events

def empty_checks():
    """A word check that hears nothing is logged with the time it took, and still never reaches the rules."""
    p = PrefixListener(Decoder("", "Can we"))
    try: got = overlapping(p, 14)
    finally: p.close()
    assert [(x["ms"], x["text"]) for x in p.log] == [(128, ""), (352, "Can we")] and all(x["took"] >= 0 and not x["late"] for x in p.log), p.log
    assert got == [(352, "Can we")], got

def late_checks():
    """A result that arrives after you stopped talking is logged as late and not used."""
    p = PrefixListener(Decoder("Can we"))
    try:
        for i in range(7): p.push(np.zeros(512, np.float32), SimpleNamespace(replying=True, over=32))
        time.sleep(.05); assert p.push(np.zeros(512, np.float32), SimpleNamespace(replying=True, over=0)) is None
    finally: p.close()
    assert [(x["ms"], x["late"]) for x in p.log] == [(128, True)], p.log

def endings():
    """A complete request ending in "into" or "like" is answered when the detector agrees, and only then."""
    on = dict(fixes=("endings",)); good, weak = [.38] * 160, [.2] * 160
    for t in ("I need a new book to dive into.", "What's the latest smartphone like?", "What kinds of books do you think I would like?", "What is it like"):
        assert phrase(t, good)[1] == 4000, t                                # today
        assert phrase(t, good, **on)[1] == 608 and phrase(t, good, **on)[0].why["rule"] == "complete ending", t
        assert phrase(t, weak, **on)[1] == 4000, t                          # the detector doubts it: wait, as today
    for t in ("I'd like", "I would like", "I was looking for something like", "Maybe we could go and look into", "Can you find me things like", "I want to talk about", "I need a new book to",
              "What are some good bands like", "What do you know about bands like", "I want to look into", "How do I get into"):
        assert phrase(t, good, **on)[1] == phrase(t, good)[1] == 4000, t    # still unfinished

def thinking():
    """Asking for time to think is a request to wait, until you say something else."""
    on = dict(fixes=("thinking",)); sure = [.4] * 200
    for t in ("My favorite would have to be so Let me think.", "There's this one band. Yes. let me remember.", "What was it called? Let me think about it", "Let me see, um", "Give me a second.", "Hang on a minute"):
        assert (phrase(t, sure)[1] or 9999) < 5600, t
        assert phrase(t, sure, **on)[1] == 5600 and phrase(t, sure, **on)[0].why["rule"] == "asked for time", t
    for t in ("Let me think. What is the capital of France?", "Let me remember. It was Inception", "What should I think about", "Let me know what you think", "What does let me see mean"):
        assert phrase(t, sure, **on)[1] == phrase(t, sure)[1], t            # you went on, or it isn't a request for time
    assert phrase("Wait a second", sure, **on)[1] == 192                    # still just goes quiet

def volume():
    """Recognising "mm-hmm" brings the voice back at once and changes nothing else."""
    on = dict(fixes=("volume",)); vols = lambda l: [x[1] for x in l.out.did if x[0] == "volume"]
    l, feed = loop(side={128: "Yeah"}); feed(.9, 10); assert vols(l) == [.25]                        # today: stays low
    l, feed = loop(side={128: "Yeah"}, **on); feed(.9, 10)
    assert vols(l) == [.25, 1.] and l.policy.lowered and l.policy.heard == "Yeah" and "clear" not in l.out.did, l.out.did
    assert [e["event"] for e in l.events if e["event"] in ("lower", "louder")] == ["lower", "louder"]
    feed(0., 12); assert not l.policy.lowered and l.policy.replying and "stop" not in l.out.did        # ends as it does today
    l, feed = loop(side={128: "Oh", 352: "Oh before I forget"}, **on); feed(.9, 12)
    assert vols(l)[:2] == [.25, 1.] and "stop" in l.out.did, l.out.did                                # it was an interruption after all: still caught
    l, feed = loop(**on); feed(.9, 5); l.words.put("Mm-hmm"); feed(.9); assert vols(l) == [.25, 1.]    # the main recognizer counts too
    l, feed = loop(side={128: "Can we"}, **on); feed(.9, 10); assert 1. not in vols(l)[:vols(l).index(.25) + 1] and "stop" in l.out.did and not [e for e in l.events if e["event"] == "louder"]
    l, feed = loop(side={128: "with", 352: ""}, **on); feed(.9, 14); assert vols(l) == [.25]          # unclear words: stays low
    l, feed = loop(side={128: "Yeah", 736: "Okay"}, **on); feed(.9, 8); feed(0., 12); n = len(vols(l)); feed(.9, 18); assert vols(l)[n:] == [.25, 1.], vols(l)      # works again the next time

def check224():
    """The extra check comes at 224 ms, and the others stay where they were."""
    heard = lambda **k: (lambda p: (overlapping(p, 30), p.close(), [x["ms"] for x in p.log])[2])(PrefixListener(Decoder(), **k))
    assert heard() == [128, 352, 736] and heard(checks=(128, 224, 352, 736)) == [128, 224, 352, 736]

def listen():
    """The side recognizer gets a moment to take in the audio before it is told to finish. Off: the two go together, as before."""
    class Timed(Decoder):
        def feed(self, x): self.fed = time.monotonic()
        def settle(self, t): waits.append(time.monotonic() - self.fed); return ""
    def heard(**k): waits.clear(); p = PrefixListener(Timed(), **k); overlapping(p, 30); time.sleep(.1); p.close(); return list(waits)
    waits = []; off, on = heard(), heard(gap=.02)
    assert len(off) == len(on) == 3 and max(off) < .015 and min(on) >= .02, (off, on)
    import voice; made = []
    class Side:                                          # what the real Loop asks for
        def __init__(self, r, **k): made.append(k)
    old = voice.PrefixListener, voice.STT, voice.SileroVAD, voice.Turn1MiniOnnx
    voice.PrefixListener = Side; voice.STT = lambda f: SimpleNamespace(ready=SimpleNamespace(wait=lambda t: True)); voice.SileroVAD = lambda: None; voice.Turn1MiniOnnx = lambda p: None
    try: [Loop(None, None, SimpleNamespace(stream=lambda t: [np.zeros(1)]), log=lambda *_: None, phrase=True, fixes=f) for f in ((), ("listen",), ("check224",))]
    finally: voice.PrefixListener, voice.STT, voice.SileroVAD, voice.Turn1MiniOnnx = old
    assert [k.get("gap", 0) for k in made] == [0, .02, 0] and [len(k["checks"]) for k in made] == [3, 3, 4], made

def switches():
    """Each fix turns on alone, and a misspelled name is refused instead of silently testing nothing."""
    from voice import FIXES, chosen
    assert FIXES == ("endings", "thinking", "volume", "check224", "listen") and chosen("") == frozenset() and chosen("volume, endings") == {"volume", "endings"} and chosen("all") == set(FIXES)
    try: chosen("volum")
    except ValueError: pass
    else: raise AssertionError("accepted a misspelled name")

if __name__ == "__main__":
    tests = [f for n, f in list(globals().items()) if callable(f) and getattr(f, "__module__", "") == "__main__" and f.__doc__ and n in (sys.argv[1:] or ("reasons", "waits", "stop_reasons", "empty_checks", "late_checks", "endings", "thinking", "volume", "check224", "listen", "switches"))]
    bad = 0
    for f in tests:
        try: f(); print("ok  ", f.__name__)
        except Exception as e: bad += 1; print("FAIL", f.__name__, type(e).__name__, str(e)[:300])
    sys.exit(bool(bad))
