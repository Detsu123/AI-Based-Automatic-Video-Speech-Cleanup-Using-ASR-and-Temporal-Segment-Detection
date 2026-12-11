"""Stage 5: decision layer. Per-token p(remove) -> cut intervals for the editor.

1. threshold p(remove)                     (default 0.75: precision over recall)
2. merge adjacent removed tokens into one interval
3. widen each interval to the middle of the silence around it (cuts land in silence)
4. long pauses: shorten every silence > max_pause down to keep_pause
5. drop cuts shorter than min_cut (200 ms) - many micro-cuts make the video jitter
6. merge cuts that are closer than 100 ms
7. if WORD cuts (not pause shortening) exceed max_remove (25%) of the video, refuse:
   that many "fillers" signals an ASR failure. Shortening silence is not counted -
   a lecturer writing on the board can legitimately produce lots of it.
"""
from __future__ import annotations


def decide(toks: list[dict], total: float, threshold: float = 0.75, max_pause: float = 1.0,
           keep_pause: float = 0.3, min_cut: float = 0.2, max_remove: float = 0.25) -> dict:
    cuts: list[dict] = []
    n = len(toks)
    i = 0
    while i < n:
        if toks[i]["p_remove"] < threshold:
            i += 1
            continue
        j = i
        while j + 1 < n and toks[j + 1]["p_remove"] >= threshold:
            j += 1
        left_edge = toks[i - 1]["end"] if i > 0 else 0.0
        right_edge = toks[j + 1]["start"] if j + 1 < n else total
        a = (left_edge + toks[i]["start"]) / 2      # middle of the silence before
        b = (toks[j]["end"] + right_edge) / 2       # middle of the silence after
        a, b = max(a, left_edge), min(b, right_edge)
        cuts.append({"start": a, "end": b, "tokens": toks[i:j + 1],
                     "reason": "+".join(sorted({t["reason"] for t in toks[i:j + 1]}))})
        i = j + 1

    word_cut_sec = sum(c["end"] - c["start"] for c in cuts)

    # long pauses between kept material
    removed = {id(t) for c in cuts for t in c["tokens"]}
    kept = [t for t in toks if id(t) not in removed]
    bounds = [(0.0, 0.0)] + [(t["start"], t["end"]) for t in kept] + [(total, total)]
    for (_, e1), (s2, _) in zip(bounds, bounds[1:]):
        gap = s2 - e1
        if gap > max_pause:
            mid = (e1 + s2) / 2
            cuts.append({"start": mid - (gap - keep_pause) / 2, "end": mid + (gap - keep_pause) / 2,
                         "tokens": [], "reason": "PAUSE"})

    # union, then drop micro cuts
    cuts.sort(key=lambda c: c["start"])
    merged: list[dict] = []
    for c in cuts:
        if merged and c["start"] <= merged[-1]["end"] + 0.1:
            m = merged[-1]
            m["end"] = max(m["end"], c["end"])
            m["tokens"] = m["tokens"] + c["tokens"]
            m["reason"] = "+".join(sorted(set(m["reason"].split("+")) | set(c["reason"].split("+"))))
        else:
            merged.append(dict(c))
    final = [c for c in merged if c["end"] - c["start"] >= min_cut]
    for c in final:
        c["start"], c["end"] = round(max(0.0, c["start"]), 3), round(min(total, c["end"]), 3)

    removed_sec = sum(c["end"] - c["start"] for c in final)
    ratio = removed_sec / total if total else 0.0
    word_ratio = word_cut_sec / total if total else 0.0
    return {"cuts": final, "removed_sec": round(removed_sec, 3), "ratio": round(ratio, 4),
            "word_ratio": round(word_ratio, 4),
            "dropped_micro": len(merged) - len(final), "refused": word_ratio > max_remove,
            "params": {"threshold": threshold, "max_pause": max_pause, "keep_pause": keep_pause,
                       "min_cut": min_cut, "max_remove": max_remove}}
