"""Suppress leading synthetic silence once, preserving consonants and word timing."""
import numpy as np

def attack(chunks,rate):
    """Yield from 20 ms before the first 5 ms frame with RMS above -60 dBFS.
    Retain at most a quarter second while looking for the start. If uncertain,
    pass everything through unchanged. Never shorten a pause within a reply.
    """
    chunks=iter(chunks)
    frame=max(1,rate//200)
    pending=np.empty(0,dtype=np.float32)
    for chunk in chunks:
        pending=np.concatenate([pending,chunk])
        n=len(pending)//frame
        if not n:
            continue
        power=np.mean(pending[:n*frame].reshape(n,frame)**2,axis=1)
        active=np.flatnonzero(power>=1e-6)
        if len(active) or len(pending)>=rate//4:
            begin=max(0,int(active[0])*frame-rate//50) if len(active) else 0
            yield pending[begin:]
            yield from chunks
            return
    if len(pending):
        yield pending

def release(chunks, rate, keep_ms=120):
    """Withhold quiet frames at the end. Flush all of them if speech resumes.

    The synthesizer may produce long stretches of breath or quiet after a
    short phrase. Cap only the trailing quiet. Internal gaps stay intact.
    """
    frame = max(1, rate // 100)
    keep = round(rate * keep_ms / 1000)
    quiet = []
    for chunk in chunks:
        if not len(chunk):
            continue
        x = np.asarray(chunk)
        power = np.add.reduceat(x*x, np.arange(0, len(x), frame))
        active = np.flatnonzero(power > frame * 1.e-6)
        if not len(active):
            quiet.append(x)
            continue
        stop = min(len(x), (int(active[-1])+1) * frame)
        if quiet:
            yield np.concatenate([*quiet,x[:stop]])
            quiet.clear()
        else:
            yield x[:stop]
        if stop < len(x):
            quiet.append(x[stop:])
    if quiet and keep:
        yield np.concatenate(quiet)[:keep]
