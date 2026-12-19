"""Experimental causal endpoint policy. Tracks cadence and relative vocal register."""
import re
import numpy as np
from policy import Policy, CHUNK_MS, unfinished, hush
SR, HOP, WIN, NFFT = (16000, 160, 800, 2048)
LMIN, LMAX = (SR // 400, SR // 65 + 1)
LOW = np.clip((1200 - np.fft.rfftfreq(NFFT, 1 / SR)) / 300, 0, 1)

def frames(a):
    a = np.r_[np.zeros(WIN - HOP, np.float32), a]
    n = (len(a) - WIN) // HOP + 1
    return np.lib.stride_tricks.sliding_window_view(a, WIN)[::HOP][:n].astype(np.float64)

def ncc(X):
    """Normalized autocorrelation at every lag, each lag normalized by the energy of the two stretches it compares."""
    X = X - X.mean(1, keepdims=True)
    X = np.fft.irfft(np.fft.rfft(X, NFFT) * LOW, NFFT)[:, :WIN]
    f = np.fft.rfft(X, NFFT)
    r = np.fft.irfft(f * f.conj(), NFFT)[:, :LMAX + 2]
    e = np.cumsum(np.c_[np.zeros(len(X)), X ** 2], 1)
    L = np.arange(LMAX + 2)
    return r / np.sqrt(e[:, WIN - L] * (e[:, [WIN]] - e[:, L]) + 1e-09)

def track(a):
    """-> f0 in Hz (nan where unvoiced), level in dB over 40 ms. Both every 10 ms."""
    X = frames(a)
    R = ncc(X)
    rms = 10 * np.log10((X[:, -640:] ** 2).mean(1) + 1e-12)
    lev = 10 * np.log10((X ** 2).mean(1) + 1e-12)
    f0 = np.full(len(X), np.nan)
    prev, gap = (None, 99)
    for k in range(len(X)):
        gap += 1
        if lev[k] < -60 or lev[k] < lev[max(0, k - 200):k + 1].max() - 35:
            continue
        r = R[k]
        c = np.arange(LMIN, LMAX + 1)
        c = c[(r[c] >= r[c - 1]) & (r[c] > r[c + 1]) & (r[c] >= 0.6)]
        if not len(c):
            continue
        d = r[c - 1] - 2 * r[c] + r[c + 1]
        top = r[c] - (r[c - 1] - r[c + 1]) ** 2 / (8 * np.minimum(d, -1e-09))
        s = top - 0.04 * np.log2(c / LMIN)
        if prev and gap <= 10:
            s = s - 0.15 * np.minimum(np.abs(np.log2(SR / c / prev)), 1)
        l = c[np.argmax(s)]
        d = r[l - 1] - 2 * r[l] + r[l + 1]
        l = l + (0.5 * (r[l - 1] - r[l + 1]) / d if d < 0 else 0)
        f0[k] = prev = SR / l
        gap = 0
    return (f0, rms)
st = lambda f: 12 * np.log2(f / 100)

def slope(x, y):
    """Robust line: the median slope over all pairs of points at least 30 ms apart."""
    i, j = np.triu_indices(len(x), 3)
    return float(np.median((y[j] - y[i]) / (x[j] - x[i]))) if len(i) else np.nan

def steady(f):
    """Drop pitch runs under 50 ms. A run breaks at an unvoiced frame or a jump of more than 4 semitones."""
    f = f.copy()
    v = ~np.isnan(f)
    p = st(np.where(v, f, 100.0))
    new = np.r_[True, ~(v[1:] & v[:-1] & (np.abs(np.diff(p)) <= 4))]
    run = np.cumsum(new)
    f[np.bincount(run)[run] < 5] = np.nan
    return f
NAMES = ('f0_slope', 'f0_change', 'f0_height', 'missing', 'rms_slope', 'f0_hz')

def words(text):
    return re.findall("[a-z0-9']+", text.lower().replace('’', "'"))
FILL = set('um uhm uh hmm erm er ah eh mm'.split())
SOCIAL = set('hi hello hey good morning afternoon evening thank thanks you there yes yeah no sure okay ok well so please alright right fine very much'.split())
DIGIT = set('oh zero one two three four five six seven eight nine'.split())
TENS = set('ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety'.split())
TAIL = set("to from with about between into on at for in since until through around during by as that this also then so really very just like there's it's some please".split())

def count(w):
    n = 0
    for i, v in enumerate(w):
        if v in DIGIT:
            n += int(not (i and w[i - 1] in TENS and w[i - 1].endswith('ty')))
        elif v in TENS:
            n += 2
        else:
            n += sum((x.isdigit() for x in v))
    return n

def need(question):
    q = question.lower()
    asks = re.findall('[^.!?]*\\?', q)
    if asks:
        q = asks[-1]
    if not q:
        return ('', 0)
    has = lambda pattern: bool(re.search(pattern, q))
    if has('is that|correct\\?|right\\?|would you like|do you (want|need)|anything else'):
        return ('polar', 0)
    if has('last (four|4)|expir'):
        return ('count', 4)
    if has('phone|call.?back|contact number'):
        return ('count', 10)
    if has('email|e-mail'):
        return ('email', 0)
    if has('address|street'):
        return ('address', 0)
    if has('card number'):
        return ('count', 16)
    if has('zip|postal'):
        return ('count', 5)
    if has('number|digits|\\bcode\\b|\\bid\\b'):
        return ('sequence', 0)
    if has('full name|first and last'):
        return ('name', 0)
    if has('help|assist|what brings|describe|what happened|tell me more|problem|issue'):
        return ('request', 0)
    return ('', 0)
ASK = set("who what when where why how which what's where's who's how's is do are should would could will can does did has have tell show find set make give explain describe write read create suggest list name compare recommend summarize play repeat help remind translate call check".split())
LEAD = set('hey hello hi okay ok well uh um so alright also and actually please'.split())
DANGLING = set('to about with during into from between of than or and but then very really around like because though'.split())

def act(text):
    w = words(text)
    if not w:
        return 'unheard'
    if hush(text):
        return 'hush'
    if unfinished(text) or w[-1] in FILL | DANGLING or w[-2:] in (['let', 'me'], ['you', 'know'], ['i', 'mean']):
        return 'open'
    while len(w) > 1 and w[0] in LEAD:
        w = w[1:]
    if w[0] in ASK and len(w) > 1:
        return 'direct'
    if len(w) >= 4 and w[:2] in (['i', 'need'], ['i', 'want'], ["i'd", 'like'], ['i', 'would']):
        return 'task'
    if len(w) > 1 and w[0] in ('i', "i'm", "i've", 'we', "we're", 'my', 'our'):
        return 'narrative'
    return 'neutral'

STRONG = 0.3                                             # detector score that settles an ambiguous ending. Same level as the wary rule
def complete(text):
    """Ends in "into" or "like", but as a whole request: "a new book to dive into", "what is it like"."""
    w = words(text)
    while len(w) > 1 and w[0] in LEAD:
        w = w[1:]
    if len(w) < 4:
        return False
    asks = w[0] in ('what', "what's", 'whats', 'which', 'who', "who's")
    if w[-1] == 'into':
        return asks or (w[-3] == 'to' and w[-4] not in ('want', 'need', 'like', 'love', 'have', 'going', 'trying', 'try'))
    if w[-1] == 'like' and asks:
        if w[-2] in ('would', 'i', 'you', 'he', 'she', 'they', 'we', 'people'):
            return True
        return (w[0] in ("what's", 'whats') or w[1] in ('is', 'are', 'was', 'were')) and not set(w) & {'a', 'an', 'some', 'any', 'other', 'good', 'best', 'something', 'things'}
    return False

TIME = re.compile(r"\b(let me (just )?(think|see|remember)( about (it|that|this))?( for a (second|sec|minute|moment))?|give me a (second|sec|minute|moment)|one moment|hang on( a (second|sec|minute|moment))?|hold that thought)$")
def asks_for_time(text):
    """The last thing said is "let me think" or similar."""
    last = [s for s in (words(x) for x in re.split('[.!?]+', text)) if any(x not in FILL for x in s)]
    if not last:
        return False
    w = last[-1]
    while w[-1] in FILL:
        w = w[:-1]
    return bool(TIME.search(' '.join(w)))

class Phrase(Policy):

    def __init__(self, *a, fixes=()):
        self.fixes = frozenset(fixes)                    # "endings", "thinking": see complete() and asks_for_time()
        self.hz = []
        self.rank = 0.5
        self.why = {}                                    # why it last spoke or is waiting
        super().__init__(*a)

    def offset(self, a):
        f, r = track(a)
        f = steady(f)
        v = f[np.isfinite(f)]
        if len(v) < 8:
            self.rank = 0.5
            return
        self.hz = (self.hz + v.tolist())[-3000:]
        x = np.array(self.hz)
        self.rank = np.mean(x < np.median(v[-30:])) if len(x) >= 150 else 0.5

    def _listen(self, score):
        if self.speech:
            if self.silence >= 384:
                self.gaps.append(self.silence)
                self.burst = 0
            self.burst += CHUNK_MS
            self.first_peak = 0.0
        if self.speech or not self.open or self.voiced < self.c.min_voiced_ms or (score is None):
            self.why = {}
            if score is None and self.open and not self.speech:
                self.explain('detector down', self.c.fallback_ms)
            return super()._listen(score)
        self.onset = 0
        self.silence += CHUNK_MS
        self.best = max(self.best, score)
        if self.silence <= 480:
            self.first_peak = self.best
        act = []
        if not self.drafted and (self.best > 0.1 or self.silence >= 928):
            self.drafted = True
            act.append('draft')
        if self.ready():
            if not self.drafted:
                act.append('draft')
            self._clear()
            self.replying = True
            act.append('speak')
        return act

    def _clear(self):
        super()._clear()
        self.gaps = []
        self.first_peak = 0.0
        self.burst = 0
        self.mode = 'unheard'
        self.request = ''
        self.length = 0
        self.hanging = self.complete = self.thinking = False

    def language(self, q, text):
        self.mode = act(text)
        self.request = need(q)[0]
        if self.request in ('count', 'email', 'address', 'name'):
            k, n = need(q)
            w = words(text)
            if k == 'count' and count(w) > 0:
                self.mode = 'open' if count(w) < n else 'answer'
            elif k == 'email' and ('at' in w or '@' in text):
                self.mode = 'answer' if set(w) & {'com', 'net', 'edu', 'org', 'gov'} else 'open'
        w = words(text)
        self.length = len(w)
        self.complete = 'endings' in self.fixes and complete(text)
        self.thinking = 'thinking' in self.fixes and asks_for_time(text)
        self.hanging = bool(w) and (w[-1] in FILL or w[-1] in {'the', 'a', 'an', 'my', 'our', 'your', 'because', 'during', 'and', 'but', 'or', 'with', 'to'} or w[-2:] in (['can', 'you'], ['would', 'you'], ['could', 'you']))

    def rule(self):
        """-> (which rule applies now, how many ms of quiet it needs). Both can change while the quiet goes on."""
        peak = self.best
        edge = self.first_peak
        if self.mode == 'hush':
            return 'hush', 192
        if self.mode == 'answer':
            return 'answer', 288
        if self.thinking:
            return 'asked for time', 5600
        if self.hanging:
            return 'hanging', 5600 if self.gaps else 800 if peak > 0.55 else 4000
        if self.complete and not self.unfinished and peak > STRONG:
            return 'complete ending', 608
        if self.mode == 'open' or self.unfinished:
            return 'unfinished', 800 if peak > 0.55 else 4000
        pacing = max(self.gaps, default=0) > 1000
        short = self.burst < 1450
        if short and (pacing or self.length <= 2) and (self.rank > 0.5) and (edge < 0.15):
            return 'short fragment', 4000
        if self.mode == 'direct' and (not pacing) and (edge > 0.15):
            return 'direct', 224
        if pacing:
            if self.rank < 0.25 and edge > 0.01:
                return 'low pitch', 448
            if edge < 0.05 and peak < 0.35:
                return 'slow talker', 4000
        if self.mode == 'narrative' and (not self.request) and (edge < 0.05):
            return 'narrative', 4000
        if self.wary and (not self.told):
            return 'wary', 608 if peak > 0.3 else 4000
        return 'ordinary', 608 if peak > 0.15 else 2500 if peak >= 0.05 else 4000

    def ready(self):
        name, need = self.rule()
        self.explain(name, need)
        return self.silence >= need

    def explain(self, name, need):
        """For the log only. No rule reads it."""
        self.why = dict(rule=name, need=need, quiet=self.silence, peak=round(float(self.best), 3), edge=round(float(self.first_peak), 3), mode=self.mode, rank=round(float(self.rank), 2))
