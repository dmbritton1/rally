"""Work a question out before answering, but only when it needs it. Used by voice.py --reason. Talks to the local Ollama server only.

Everyday requests go to the usual model, unchanged. A question with sums, rules or comparisons in it goes to a second model that works
it out step by step first. Only one of the two is in memory at a time. The working is never spoken and never enters the history:
reply() yields "" meanwhile, so a cancelled draft stops at once, and nothing that sounds like an answer comes out before "Answer:"."""
import json, re, subprocess, threading, time, urllib.request

MODEL = "hf.co/unsloth/Qwen3-1.7B-GGUF:Q4_K_M"
HOW = ("\n\nWork it out in short lines, one step per line, as many as you need. Use every fact that matters, including limits, exceptions and corrections."
       " If something needed was never given, say so instead of guessing. Then finish with one line: \"Answer:\" followed by the final answer.")
SYSTEM = "You are a helpful voice assistant."               # not voice.py's own instruction: asking for short spoken replies here cuts the working short

# --- which questions need it? Wording only: it slowed 1% of everyday requests in testing.
NUMWORD = "one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|half|twice|double|triple|quarter|dozen"
NUMBER = re.compile(rf"\$?\d[\d,.:]*|\b(?:{NUMWORD})\b", re.I)
ASKS = re.compile(r"\b(how (?:much|many|long|far|old|late|tall|heavy|fast)|what(?:'s| is| will| would| was)? (?:the |my |our )?(?:total|cost|price|change|time|number|date|day|bill)|when (?:will|do|does|should|would)|which (?:is|one|costs?|takes|way)|will (?:it|i|we|they|there|that)|do (?:i|we) have|is (?:it|that|there|my)|can (?:i|we|she|he|they|everyone)|am i|are we|should i)\b", re.I)
RULE = re.compile(r"\b(if|unless|except|only|but|as long as|at least|at most|no more than|must|have to|allowed|free|under|over|before|after|every|each|per|left|altogether|total|enough|cheaper|more|less|faster|instead|actually|no wait|sorry|split|off|percent)\b", re.I)
EITHER, MINE = re.compile(r"\b\w+ or (?:the |a |an )?\w+"), re.compile(r"\b(?:I|we|my|our|I'm|I'll|I'd|I've)\b")
QUESTION = re.compile(r"(?:^|[.!?,]\s+|\b(?:so|and|then|but)\s+)(?:how|what|when|where|which|who|why|will|would|do|does|did|can|could|is|are|am|should|have|has)\b", re.I)
def asking(text): return "?" in text or bool(QUESTION.search(text))         # speech recognition sometimes writes a full stop instead
def facts(text):
    numbers, rules = min(len(NUMBER.findall(text)), 6), min(len({x.lower() for x in RULE.findall(text)}), 6)
    long, several = len(text.split()) >= 10, len(re.findall(r"[.!?](?:\s|$)", text)) >= 2
    return asking(text) and bool(numbers >= 4 or numbers >= 2 and long and (ASKS.search(text) or numbers+rules >= 3)
                                 or several and (numbers >= 1 and numbers+rules >= 3 or rules >= 3) or long and EITHER.search(text) and MINE.search(text))
def hard(text, history=()):
    """Also true for a short follow-up with a number, right after a question that needed it ("And for 12 people?")."""
    last = [m["content"] for m in history if m["role"] == "user"][-1:]
    return facts(text) or bool(last and facts(last[0]) and asking(text) and NUMBER.search(text) and len(text.split()) < 20)

class Swap:
    """Keeps exactly one of two Ollama models loaded, and never changes over while the other is still writing."""
    def __init__(self, url, chat, think, ctx): self.url, self.chat, self.think, self.ctx, self.now, self.users, self.free = url, chat, think, ctx, None, 0, threading.Condition()
    def _post(self, **body):
        r = urllib.request.Request(self.url + "/api/generate", json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(r, timeout=60) as f: f.read()
    def _loaded(self):
        with urllib.request.urlopen(self.url + "/api/ps", timeout=10) as f: return [m["name"] for m in json.load(f)["models"]]
    def _servers(self): return set(subprocess.run(["pgrep", "-f", "llama-server|ollama runner"], capture_output=True, text=True).stdout.split())
    def to(self, model, still=lambda: True, use=False):
        """Load `model`, unloading the other first. False if the request went stale while waiting. use=True: hold it until done()."""
        with self.free:
            while self.now != model and self.users: self.free.wait(.05)
            if not still(): return False
            if self.now != model:
                other = self.chat if model == self.think else self.think; self.now = None
                if other in self._loaded():
                    old = self._servers(); self._post(model=other, keep_alive=0); end = time.monotonic() + 5
                    while old & self._servers() and time.monotonic() < end: time.sleep(.01)      # Ollama says "unloaded" a little before the memory is free
                self._post(model=model, keep_alive="30m", **(dict(options=dict(num_ctx=self.ctx)) if model == self.think else {})); self.now = model
            self.users += use; return True
    def done(self):
        with self.free: self.users -= 1; self.free.notify_all()

class Thinker:
    name = "thinker"
    def __init__(self, chat, model=MODEL, url="http://localhost:11434", ctx=2048, cap=220):
        self.chat, self.model, self.url, self.ctx, self.cap = chat, model, url, ctx, cap
        self.swap, self.asked, self.back, self.working = Swap(url, chat.model, model, ctx), 0, True, ""
    def slow(self, text, history=()): return hard(text, history)
    def reply(self, history):
        q = history[-1]["content"]; self.asked += bool(q); mine = self.asked; still = lambda: self.asked == mine      # a newer request makes this one stale
        slow = self.slow(q, history[:-1])
        if not q and self.swap.now == self.model: return  # only a head start, and a hard question may still be going on
        if slow:
            yield ""
            try: ready = self.swap.to(self.model, still, use=True)
            except OSError: slow = False                  # the second model won't load: answer the usual way
        if not slow: ready = self.swap.to(self.chat.model, still, use=True)
        if not ready: return
        try: yield from self._work(history) if slow else self.chat.reply(history)
        finally: self.swap.done()
        if slow and self.back: threading.Thread(target=self.swap.to, args=(self.chat.model, still), daemon=True).start()   # back to normal while the answer is spoken
    def _stream(self, prompt, n):
        body = dict(model=self.model, prompt=prompt, raw=True, stream=True, keep_alive="30m", options=dict(num_ctx=self.ctx, num_predict=n, temperature=0, stop=["<|im_end|>", "<|im_start|>"]))
        r = urllib.request.Request(self.url + "/api/generate", json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(r, timeout=120) as f:
            for line in f:
                d = json.loads(line)
                if d.get("error"): raise OSError(d["error"])
                if not d.get("done"): yield d.get("response", "")
    def _work(self, history):
        say = lambda role, text: f"<|im_start|>{role}\n{text}<|im_end|>\n"
        base = say("system", SYSTEM) + "".join(say(m["role"], m["content"]) for m in history[:-1]) + say("user", history[-1]["content"] + HOW) + "<|im_start|>assistant\n<think>\n\n</think>\n\n"; text = ""
        for t in self._stream(base, self.cap):
            text += t; yield ""
            if re.search(r"answer:", text, re.I): break
        if not re.search(r"answer:\W*$", text, re.I): text = text.rstrip() + "\nAnswer:"     # ran out of room, or forgot the line
        self.working = text; said, told = "", 0
        for t in self._stream(base + text, 90):
            said += t.replace("*", ""); left = re.sub(r"^\s*(?:answer:\s*)*", "", said, flags=re.I)      # it sometimes writes the label twice
            if "answer:".startswith(left.strip().lower()): continue
            line, *more = left.split("\n"); yield line[told:]; told = len(line)
            if more: break

if __name__ == "__main__":                                # python reason.py: checks the choosing without any model
    sums = "Pens are $3 each and I buy 4 of them with a $20 bill. How much change do I get?"; before = [dict(role="user", content=sums), dict(role="assistant", content="$8.")]
    assert hard(sums) and hard(sums.replace("?", ".")) and hard("And if I buy 5?", before)
    assert not hard("How long does rice keep in the fridge?") and not hard("Thanks! Who invented pens?", before) and not hard("") and not hard("I bought 3 apples and 4 pears."); print("ok")
