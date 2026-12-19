"""Run: python test_voice.py   Cases marked (seen) are real output from Apple's recognizer."""
import policy
import json, threading, time, types
from voice import STT, Loop, Reply, best, pieces, window
policy.check()
assert best(".", "Wait, stop.", True) == "Wait, stop."                      # (seen) tail only
assert best(",...", "Wait, stop.", False) == "Wait, stop."                          # (seen) no words
assert best("in the m.", "In the mornings.", True) == "In the mornings."            # (seen) last word clipped
assert best(",.. Hold on a second.", "Hold on a 2nd.", True) == "Hold on a second."   # (seen)
assert best("What can you tell me", "What can you tell me about", False) == "What can you tell me"   # an ordinary final wins
assert best(".......... some bread.", "Eggs and Some bread.", False) == "Eggs and Some bread."   # (seen) start dropped
assert best("", "", True) == ""
assert [len(window(list(range(n)))) for n in (0, 12, 13, 20, 21)] == [0, 12, 5, 12, 5] and window(list(range(14)))[0] == window(list(range(20)))[0]
assert list(pieces(["Sure, I can ", "help with that, and ", "Dr. Lee is in. ", "Anything else?"])) == ["Sure, I can help with that,", "and Dr. Lee is in.", "Anything else?"]
assert list(pieces(["Yes."])) == ["Yes."] and list(pieces([])) == []
def heard(mark, *events):
    """What STT keeps from a list of (start, end, text, final) after a clear() at `mark`."""
    s = STT.__new__(STT); s.on_words, s.lock, s.final, s.partial, s.start, s.asked, s.mark = (lambda t: None), threading.Lock(), "", "", 0.0, 0.0, mark
    s._read(types.SimpleNamespace(stdout=[json.dumps(dict(start=a, end=b, text=t, final=f)) for a, b, t, f in events])); return s.text()
assert heard(10, (8, 10, "old words.", True), (9, 11.5, "I would like", False)) == "I would like"    # (seen) segment opened before the clear
assert heard(10, (8, 9.9, "old", False), (8, 10, "old words.", True)) == ""
def loop(pending="", early=False):
    """A Loop without audio or models."""
    l = Loop.__new__(Loop); l.history, l.events, l.cut, l.pending, l.log = [], [], [], pending, lambda t: None
    l.policy = types.SimpleNamespace(early=early); l.out = types.SimpleNamespace(stop=lambda: None, volume=lambda v: None); return l
def stopped(played, early):
    """What is kept of "I need a gift for my brother" when its reply is stopped."""
    l = loop(early=early); l.reply = r = Reply(1); r.user = "I need a gift for my brother"; r.first = time.monotonic() - played; l.act("stop"); return l.pending, len(l.history)
assert stopped(1.2, False) == stopped(1.6, True) == ("I need a gift for my brother", 0)     # (seen, 1.50 s) you carried on: your words are joined
assert stopped(1.6, False) == stopped(8.0, False) == ("", 2)                                # a real interruption: they aren't
l = loop("I need a gift for my brother"); assert l.turn("into fishing") == "I need a gift for my brother into fishing" and l.history == []
l = loop("Tell me about the history of pizza"); assert l.turn("Stop. Explain how rainbows form") == "Stop. Explain how rainbows form" and l.pending == ""   # (seen) told to stop: the old question is let go
assert [m["role"] for m in l.history] == ["user", "assistant"] and l.turn("Stop.") == "Stop." and len(l.history) == 2     # ...but remembered, once
l = loop("I'm going to Chicago"); assert l.turn("Wait, in the winter") == "I'm going to Chicago Wait, in the winter"      # not a plain "wait"
print("voice checks pass")
