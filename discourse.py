"""Decide whether speech over a new answer repairs the old request or replaces it."""
import re
from policy import norm, told_to_stop, unfinished

# New questions can still refer to history. A fragment ("with the sauce",
# "in winter") needs the original premise in the same user message.
_AUX = set('do does did can could would will should has have had are is was were may might'.split())
_WH = set("why how when where who whose what which what's who's where's how's".split())
_DIRECT = set('describe explain show tell give list find read play set remind check call open change cancel switch forget'.split())
_FILL = set('oh uh um well okay ok hey sorry actually please wait no now'.split())

def independent(previous, text):
    if not previous:
        return False
    if told_to_stop(text):
        return True
    w=norm(text.replace('’',"'"))
    while w and w[0] in _FILL:
        w=w[1:]
    if not w:
        return False
    if w[:2] in (['hold','on'],['hang','on']):
        w=w[2:]
    if not w:
        return False
    if w[:3] in (['by','the','way'],['before','i','forget']) or w[:2] in (
            ['never','mind'],['new','question'],['different','question'],['one','more']):
        return True
    if w[0] in ('nevermind',"let's") or w[:2] in (['let','us'],['i','meant']):
        return True
    if w[0] in _DIRECT and len(w)>=2:
        return True
    if w[0] in _AUX and len(w)>=3:
        return True
    if w[0] in _WH and len(w)>=2:
        if w[0] in {'who','whose','which'} and w[1] not in _AUX and not previous.rstrip().endswith('?'):
            return False
        # Embedded clauses are often the missing argument of a request.
        a=norm(previous)
        if unfinished(previous) or (a and a[-1] in {'know','me','explain','wonder','about','understand'}):
            return False
        return True
    return False
