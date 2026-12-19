"""Parallel speech recognition on short prefixes, isolated from the conversation ASR.

A recognizer forced to finish a word may damage its next transcription. The
side decoder only informs floor ownership. Its words never enter a prompt.
"""
from collections import deque
import queue
import threading
import time
import numpy as np
from policy import BACKCHANNEL, STOP, kind, norm

STARTERS = set("""can what why which when who how was are could did do does but
by before is explain tell let's instead change switch would will don't""".split())

def classify(text):
    w = norm(text)
    if not w:
        return 'unsure'
    if kind(text) == 'backchannel':
        return 'agree'
    # A clipped suffix or repeated syllable is poor evidence of a new topic.
    if w[-1].endswith("'"):
        return 'unsure'
    if len(w) > 1 and w[-2] in BACKCHANNEL and len(w[-2]) >= 3 and w[-1].startswith(w[-2]):
        return 'unsure'
    if STOP.intersection(w) or w[0] in STARTERS:
        return 'take'
    if len(w) >= 2 and any(len(x) >= 3 and x not in BACKCHANNEL for x in w):
        return 'take'
    return 'unsure'

class PrefixListener:
    """One serial, bounded side channel. Old results expire with the overlap."""
    def __init__(self, recognizer, factory=None, checks=(128, 352, 736), gap=0):
        self.factory = factory
        self.checks = checks                             # ms of talking at which to look for words
        self.gap = gap                                   # seconds between sending the audio and asking for final words
        self.closed = threading.Event()
        self.recognizer = recognizer
        self.pending = queue.Queue(maxsize=2)
        self.results = queue.SimpleQueue()
        self.generation = 0
        self.recent = deque(maxlen=3)
        self.chunks = []
        self.log = []                                    # every check, also the empty and the late ones. The caller empties it
        self.worker = threading.Thread(target=self._listen, daemon=True)
        self.worker.start()

    def _listen(self):
        def prime():
            if self.factory:
                self.recognizer.feed(np.zeros(16000, dtype=np.float32))
                self.recognizer.settle(.40)
                self.recognizer.clear()
        try:
            prime()
            while True:
                item = self.pending.get()
                if item is None:
                    return
                version, samples, ms = item
                if samples is None:
                    # A finalization callback can arrive after clear(). A new
                    # analyzer prevents a previous speaker segment from leaking
                    # into the next, even when the old worker is still finishing.
                    if self.factory and not self.closed.is_set():
                        self.recognizer.close()
                        self.recognizer = self.factory()
                        self.recognizer.ready.wait(5)
                        prime()
                    continue
                if version != self.generation:
                    continue
                # Force a fresh reading of the prefix with synthetic context.
                # Do not let artificial silence advance the live clock.
                began = time.monotonic()
                self.recognizer.feed(np.pad(samples, (3200, 3200)))
                # ponytail: a fixed wait. The helper can finish before the recognizer has the audio, which then
                # leaks into the next check. Have stt.swift confirm the audio arrived if 20 ms proves too short.
                if self.gap: time.sleep(self.gap)
                text = self.recognizer.settle(.25)
                self.recognizer.clear()
                self.results.put((version, ms, text, round(time.monotonic() - began, 3)))
        finally:
            self.recognizer.close()

    def push(self, chunk, policy):
        active = policy.replying and policy.over > 0
        if not active:
            if self.chunks:
                self.generation += 1
                self.chunks.clear()
                self.recent.clear()
                while True:
                    try:
                        self.pending.get_nowait()
                    except queue.Empty:
                        break
                self.pending.put_nowait((self.generation, None, 0))
            self.recent.append(chunk.copy())
            self._result()
            return None
        if not self.chunks:
            self.chunks.extend(self.recent)
            self.recent.clear()
        if len(self.chunks) < 28:
            self.chunks.append(chunk.copy())
            elapsed = (len(self.chunks) - 3) * 32
            if elapsed in self.checks:
                try:
                    self.pending.put_nowait((self.generation, np.concatenate(self.chunks), elapsed))
                except queue.Full:
                    self.log.append(dict(ms=elapsed, text="", took=None, late=False, skipped=True))
        return self._result()

    def _result(self):
        while not self.results.empty():
            version, ms, text, took = self.results.get_nowait()
            self.log.append(dict(ms=ms, text=text, took=took, late=version != self.generation))
            if version == self.generation and text:
                return ms, text
        return None

    def close(self):
        self.closed.set()
        self.generation += 1
        self.pending.put(None)
        self.worker.join(timeout=6)

def hint(policy, ms, text):
    """Use a secondary transcript only while the same talk-over is active."""
    if not (policy.replying and policy.lowered):
        return []
    meaning = classify(text)
    if meaning == 'take':
        w = norm(text)
        # A single conjunction is often a clipped acknowledgment. A late
        # conflicting monosyllable needs the primary recognizer's vote.
        if len(w) == 1 and w[0] not in STOP:
            return []
        if ms >= 352 and len(w) >= 2 and all(x in BACKCHANNEL for x in w[-2:]):
            # A forced final can include a previous, shorter hypothesis.
            # Let the main decoder resolve ambiguous compound reactions.
            if not {'stop', 'wait', 'cancel', 'quiet'}.intersection(w):
                return []
        if len(w)==1 and policy.acknowledged and w[0] not in {'stop', 'wait', 'cancel'}:
            return []
        return policy._stop()
    if meaning == 'agree' and (not policy.heard or kind(policy.heard) == 'backchannel'):
        policy.heard = text
        # Verification at a later prefix protects longer double acknowledgments.
        if ms >= 352:
            policy.acknowledged = True
            policy.agreed_through = policy.over
    return []
