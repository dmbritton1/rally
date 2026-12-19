"""When to draft a reply, speak it, lower the voice, or stop. Pure logic: no audio, threads or clock.

Feed one 32 ms chunk at a time: push(vad_prob, score) -> list of actions.
  listening:  "draft" (start a silent reply)  "discard" (you went on talking)  "speak" (your turn is over)
  replying:   "lower" (you spoke)  "ask" (get your words now)  "restore" (you stopped, or just said mm-hmm)  "stop" (you took the floor)
Run this file to check the rules."""
from dataclasses import dataclass
import re
CHUNK_MS = 32
BACKCHANNEL = set("yeah yes yep yup uh huh uhhuh mm mhm hmm mmhmm hm ok okay right sure i see got it cool nice great oh ooh ah wow totally exactly good that's thats sweet well".split())
BACKCHANNEL |= set("all alright that indeed absolutely definitely certainly of course true agreed gotcha understood fine perfect wonderful amazing interesting fair enough makes sense".split())   # "alright" is heard as "All right."
RESUME = BACKCHANNEL | set("continue go on keep going".split())
STOP = set("stop wait hold no nope actually sorry cancel pause quiet".split())

@dataclass
class Config:
    draft_score: float = 0.10; draft_ms: int = 200      # start drafting
    draft_anyway_ms: int = 900                          # draft whatever the score, so a late answer is at least ready
    speak_score: float = 0.15; speak_ms: int = 600      # start talking
    unfinished_score: float = 0.5                       # ...needed instead when your words are clearly unfinished ("during the")
    wary_score: float = 0.3; wary_ms: int = 4000        # ...or just after a wrong start: you spoke again this soon into a reply
    timeout_ms: int = 2500                              # talk anyway after this much silence
    patient_score: float = 0.05; patient_ms: int = 4000 # ...or this much, when the detector is sure you aren't finished
    fallback_ms: int = 1000                             # silence timer if the detector fails (score None)
    onset_ms: int = 96                                  # speech needed to open a turn, or to lower the voice
    min_voiced_ms: int = 160                            # shorter sounds are noise
    stop_ms: int = 900                                  # speech over the reply that takes the floor
    early_stop_ms: int = 704; early_ms: int = 2000      # ...or this much, if it began this soon into the reply: you were probably still talking
    agree_ms: int = 1100                                # ...or this much, early or not, while every word heard so far is agreeing ("yeah okay")
    quiet_ms: int = 300                                 # silence that gives the floor back
    echo_guard_ms: int = 256                            # ignore the first moments of a reply while the echo canceller settles. Was 500: go back if it interrupts itself on speakers
    collision_ms: int = 0  # optional strong near-simultaneous speech test during echo guard
    vad_on: float = 0.5; vad_off: float = 0.35

HUSH, FILL = set("stop wait hold pause quiet cancel enough".split()), set("on a an second nd sec minute moment please be okay ok no just oh up it that thanks thank you there".split())
def hush(text):
    """Only "stop", "wait a second" and the like: go quiet instead of answering."""
    w = re.findall(r"[a-z']+", text.lower()); return bool(HUSH & set(w)) and all(x in HUSH | FILL for x in w)
def told_to_stop(text):
    """Starts with a plain "Stop." or "Wait.", whatever comes after it. "Wait, in the winter" doesn't: you may be carrying on."""
    return hush(re.split(r"[.!?]", text.strip())[0])

norm = lambda text: re.findall(r"[a-z']+", text.lower().replace("-", " "))
def kind(text):
    """What words said over the reply mean: "stop", "backchannel" or "unclear"."""
    w = norm(text)
    if not w: return "unclear"
    if STOP & set(w): return "stop"
    if all(x in BACKCHANNEL for x in w): return "backchannel"
    return "stop" if len(w) >= 3 else "unclear"

def resumes(text):
    """After a stop: "mm-hmm" or "continue" means carry on with what you were saying."""
    w = norm(text); return bool(w) and all(x in RESUME for x in w)

LOOSE = set("the a an and or but of my your his our their if because um uh uhm er during i i'm than".split())
LOOSE2 = {(a, "you") for a in ("can", "could", "would", "do")} | {(a, "to") for a in ("like", "want", "need", "have", "going")}
def unfinished(text):
    """Ends on a word that people rarely stop at."""
    w = norm(text); return bool(w) and (w[-1] in LOOSE or tuple(w[-2:]) in LOOSE2)

class Policy:
    def __init__(self, cfg=None):
        self.c = cfg or Config(); self.replying = self.speech = self.wary = self.early = False
        self.unfinished = self.told = False             # set by the caller from the words so far: they end mid-sentence, or start with a plain "stop"
        self._clear()

    def _clear(self):
        self.collision = 0
        self.acknowledged = False
        self.agreed_through = 0
        self.open = self.drafted = self.lowered = self.asked = False
        self.onset = self.voiced = self.silence = self.over = self.began = self.since_reply = 0; self.best = 0.0; self.heard = ""

    def reply_finished(self):
        """The reply ended. If you were already talking over it, that is the start of your turn."""
        if self.lowered: self._stop()
        else: self.replying = self.wary = False; self._clear()

    def push(self, vad, score):
        c = self.c
        self.speech = vad >= c.vad_on or (self.speech and vad >= c.vad_off)
        if self.replying and c.collision_ms and self.since_reply < c.echo_guard_ms:
            # The microphone still hears the user when playback starts. Require
            # sustained high confidence to reject a brief echo or a click.
            self.collision = self.collision + CHUNK_MS if vad >= .8 else 0
            if self.collision >= c.collision_ms:
                self.over = self.collision
                self.began = self.since_reply + CHUNK_MS - self.over
                return self._stop()
        return self._overlap() if self.replying else self._listen(score)

    def _listen(self, score):
        c = self.c; wary = self.wary and not self.told
        if self.speech:
            self.onset += CHUNK_MS; self.voiced += CHUNK_MS; self.silence = 0; self.best = 0.0
            if self.onset >= c.onset_ms: self.open = True
            if self.drafted: self.drafted = False; return ["discard"]
            return []
        self.onset = 0
        if not self.open: self.voiced = 0; return []
        self.silence += CHUNK_MS
        if self.voiced < c.min_voiced_ms:
            if self.silence >= c.speak_ms: self._clear()
            return []
        act = []
        if score is None: ready = draft = self.silence >= c.fallback_ms
        else:
            self.best = max(self.best, score)      # the first crossing counts, as in the benchmark
            draft = (self.silence >= c.draft_ms and self.best > c.draft_score) or self.silence >= c.draft_anyway_ms
            need = c.unfinished_score if self.unfinished else c.wary_score if wary else c.speak_score
            patient = self.unfinished or wary or self.best < c.patient_score
            ready = (self.silence >= c.speak_ms and self.best > need) or self.silence >= (c.patient_ms if patient else c.timeout_ms)
        if draft and not self.drafted: self.drafted = True; act.append("draft")
        if ready:
            if not self.drafted: act.append("draft")
            self._clear(); self.replying = True; act.append("speak")
        return act

    def _overlap(self):
        c = self.c; self.since_reply += CHUNK_MS
        if self.since_reply <= c.echo_guard_ms: return []
        if self.speech:
            if not self.over: self.began = self.since_reply - CHUNK_MS
            self.onset += CHUNK_MS; self.over += CHUNK_MS; self.silence = 0; self.asked = False
            agree_limit = max(c.agree_ms, 1760) if self.acknowledged else c.agree_ms
            limit = agree_limit if kind(self.heard) == "backchannel" else c.early_stop_ms if self.began <= c.early_ms else c.stop_ms
            if self.over >= limit: return self._stop()
            if self.onset >= c.onset_ms and not self.lowered: self.lowered = True; return ["lower"]
            return []
        self.onset = 0; self.silence += CHUNK_MS
        if self.lowered and not self.asked and self.silence >= 64: self.asked = True; return ["ask"]
        if self.silence < c.quiet_ms: return []
        self.over = 0
        self.acknowledged = False
        self.agreed_through = 0
        # "with", "Tokyo": not agreeing, so you're still going. Two-letter words are too often a misheard "oh" or "mm".
        if self.lowered and any(len(w) > 2 and w not in BACKCHANNEL for w in norm(self.heard)): return self._stop()
        if self.lowered: self.lowered = False; self.heard = ""; return ["restore"]
        return []

    def _stop(self):
        v = max(self.over, self.c.min_voiced_ms); self.wary = self.since_reply < self.c.wary_ms; self.replying = False
        self.early = self.wary and self.began <= self.c.early_ms; self._clear()       # you began talking right after the reply did: probably carrying on
        self.open = True; self.voiced = v          # what you said over the reply is the start of your next turn
        return ["stop"]

    def words(self, text):
        """Words heard over the reply. They arrive late, so they can only speed up or add a stop."""
        if not self.replying or self.since_reply <= self.c.echo_guard_ms: return []
        if self.acknowledged and self.over <= self.agreed_through + 128:
            # Both decoders heard the same short sound. Require an explicit
            # stop or corroborating non-acknowledgment words to overrule it.
            w = norm(text)
            if not STOP.intersection(w) and sum(x not in BACKCHANNEL for x in w) <= 1:
                return []
        self.heard = text; return self._stop() if kind(text) == "stop" else []

def check():
    S, Q = (0.9, 0.0), (0.0, 0.0)
    def run(p, *segs):
        out, t = [], 0
        for (v, s), ms in segs:
            for _ in range(ms // CHUNK_MS):
                t += CHUNK_MS; out += [(a, t) for a in p.push(v, s)]
        return out
    names = lambda o: [a for a, _ in o]; done = (0.0, 0.9)
    o = run(Policy(), (S, 960), (done, 960)); assert names(o) == ["draft", "speak"], o
    assert 200 <= o[0][1] - 960 <= 232 and 600 <= o[1][1] - 960 <= 632, o
    assert names(run(Policy(), (S, 960), (done, 320), (S, 320))) == ["draft", "discard"]                     # you went on talking
    o = run(Policy(), (S, 960), (Q, 4000)); assert names(o) == ["draft", "speak"] and o[1][1] - 960 >= 4000   # sure you aren't done: wait longer
    o = run(Policy(), (S, 960), ((0.0, .06), 4000)); assert 2500 <= o[1][1] - 960 <= 2532                    # unsure: wait, then answer
    o = run(Policy(), (S, 960), ((0.0, None), 1500)); assert names(o) == ["draft", "speak"] and 1000 <= o[1][1] - 960 <= 1032
    assert run(Policy(), (S, 96), (done, 2000)) == []                                                         # a cough
    assert run(Policy(), (Q, 5000)) == []
    def replying(late=3008): p = Policy(); run(p, (S, 960), (done, 640)); assert p.replying; run(p, (Q, late)); return p
    assert names(run(replying(), (S, 320), (Q, 640))) == ["lower", "ask", "restore"]                                 # mm-hmm
    assert names(run(replying(), (S, 800), (Q, 640))) == ["lower", "ask", "restore"]                                 # a long "okay"
    p = replying(); assert names(run(p, (S, 960))) == ["lower", "stop"] and p.open and not p.replying         # real interruption
    assert names(run(p, (done, 960))) == ["draft", "speak"]                                                   # ...which then gets its own answer
    p = replying(); assert p.words("wait stop") == ["stop"]; p = replying(); assert p.words("yeah okay") == [] and p.words("uh-huh") == []
    p = replying(); run(p, (S, 320), (Q, 96)); assert p.words("with") == [] and names(run(p, (Q, 300))) == ["stop"] and p.wary                  # you carry on after a wrong start
    assert names(run(p, (S, 320), ((0, .25), 3000))) == ["draft"]
    p = replying(); run(p, (S, 320), (Q, 96)); p.words("to"); assert names(run(p, (Q, 300))) == ["restore"]   # (seen) a misheard "oh"

    assert [kind(x) for x in ("All right.", "Indeed.", "I see that", "Absolutely.", "That makes sense.")] == ["backchannel"] * 5         # (seen) the first three
    def long(words, ms): p = replying(); run(p, (S, 640)); assert p.words(words) == []; return names(run(p, (S, ms), (Q, 640)))
    assert long("Yeah", 384) == ["ask", "restore"] and long("Yeah", 640) == ["stop"]                          # a long "yeah okay" is let through, but not for ever
    assert long("", 384) == ["stop"] and long("Can we", 384) == ["stop"]                                      # no words yet, or other words: the usual limit
    p = replying(); run(p, (S, 640)); p.words("Oh"); assert names(run(p, (S, 320))) == [] and p.words("Oh, before I") == ["stop"]  # more words end the wait
    p = replying(); run(p, (S, 320)); p.reply_finished(); assert p.open and not p.replying                    # the reply ends while you talk
    p = Policy(); p.unfinished = True; assert names(run(p, (S, 960), ((0, .4), 3000))) == ["draft"]
    assert [unfinished(x) for x in ("During the", "Okay, uh, can you?", "I would like to", "Thank you.", "Yes, please.", "")] == [True, True, True, False, False, False]
    p = Policy(); run(p, (S, 960), (done, 608)); assert p.replying and run(p, (S, 256)) == [] and p.words("stop") == []                 # echo guard
    o = run(p, (S, 960)); assert o[:2] == [("lower", 96), ("stop", 704)], o                                    # ...then it listens at once, even if you were already talking
    o = run(replying(640), (S, 960)); assert o == [("lower", 96), ("stop", 704)], o                            # early in a reply: stop sooner
    o = run(replying(1920), (S, 960)); assert o[-1] == ("stop", 704), o                                        # the limit depends on when you began, not on when it ends
    o = run(replying(2080), (S, 960)); assert o[-1] == ("stop", 928), o                                        # later: the usual limit
    assert names(run(replying(640), (S, 640), (Q, 640))) == ["lower", "ask", "restore"]                        # a short early "mm-hmm" is let through
    p = replying(640); run(p, (S, 640)); p.words("Oh nice"); assert names(run(p, (S, 384), (Q, 640))) == ["ask", "restore"]                # ...and a longer one, once its words are known to be agreeing
    p = replying(640); run(p, (S, 320), (Q, 1920)); assert run(p, (S, 960))[-1] == ("stop", 928)     # a second overlap is judged by its own start
    assert [kind(x) for x in ("", "Mm-hmm.", "right", "what about friday", "no", "tokyo")] == ["unclear", "backchannel", "backchannel", "stop", "stop", "unclear"]
    assert [hush(x) for x in ("Stop.", "Wait, stop.", "Hold on a 2nd.", "No.", "Wait, what about Osaka?", "")] == [True, True, True, False, False, False]
    assert kind("Ooh, that's good.") == "backchannel" and [resumes(x) for x in ("Okay. Continue.", "Mm-hmm.", "Go on", "Okay, what about Rome?", "")] == [True, True, True, False, False]
    assert [told_to_stop(x) for x in ("Stop.", "Wait. Tell me about pizza.", "Oh, hold on! What about Rome?", "Wait, in the winter", "And rice.", "")] == [True, True, True, False, False, False]
    def after(told):
        p = replying(640); run(p, (S, 320)); p.words("Stop"); assert p.wary and p.early; p.told = told; run(p, (Q, 320)); return names(run(p, (S, 960), ((0, .2), 960)))
    assert after(False) == ["draft"] and after(True) == ["draft", "speak"]                     # (seen) after a plain "stop", a finished question isn't kept waiting
    def early(late, over): p = replying(late); run(p, (S, over)); assert not p.replying; return p.early
    assert [early(640, 960), early(1920, 960), early(2080, 960), early(8000, 960)] == [True, True, False, False]              # did you begin in the first 2 s?
    p = replying(640); run(p, (S, 320), (Q, 8000)); p.words("stop"); assert not p.early        # an early "mm-hmm" doesn't make a late "stop" early
    assert [kind(x) for x in ("Sweet.", "Well, that's good.", "Well, I think", "Well, no")] == ["backchannel", "backchannel", "stop", "stop"]      # (seen) the first two
    print("policy checks pass")
if __name__ == "__main__": check()
