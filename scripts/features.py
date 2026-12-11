"""Stage 3: turn Whisper words (+ VAD) into a token table with numeric features.

Shared by the rule baseline, the neural model and clean_video.py, so training and
inference see exactly the same tokens - including <GAP> tokens for speech that
Whisper did not write down (usually a dropped аан/өө).
"""
from __future__ import annotations

from check_asr import DISCOURSE, FILLER_RE, merge, norm, speech_gaps

GAP = "<GAP>"


def build_tokens(words: list[dict], speech: list[tuple[float, float]] | None = None,
                 gaps: bool = True) -> list[dict]:
    """words: [{word,start,end,prob}] on ONE timeline. speech: VAD regions on that timeline."""
    toks = [{"word": w["word"].strip(), "start": float(w["start"]), "end": float(w["end"]),
             "prob": float(w.get("prob", 0) or 0)} for w in words if w["word"].strip()]
    if gaps and speech:
        padded = merge([(max(0.0, t["start"] - 0.1), t["end"] + 0.1) for t in toks if t["end"] > t["start"]])
        toks += [{"word": GAP, "start": a, "end": b, "prob": 0.0} for a, b in speech_gaps(merge(speech), padded)]
    toks.sort(key=lambda t: (t["start"], t["end"]))
    add_features(toks)
    return toks


def add_features(toks: list[dict]) -> None:
    n = len(toks)
    for i, t in enumerate(toks):
        t["norm"] = "" if t["word"] == GAP else norm(t["word"])
        t["is_gap"] = int(t["word"] == GAP)
        t["duration"] = round(t["end"] - t["start"], 3)
    for i, t in enumerate(toks):
        prev = toks[i - 1] if i > 0 else None
        nxt = toks[i + 1] if i + 1 < n else None
        t["pause_before"] = round(max(0.0, t["start"] - prev["end"]), 3) if prev else 0.0
        t["pause_after"] = round(max(0.0, nxt["start"] - t["end"]), 3) if nxt else 0.0
        t["is_filler"] = int(bool(t["norm"]) and bool(FILLER_RE.match(t["norm"])))
        t["is_discourse"] = int(t["norm"] in DISCOURSE)
        t["is_repeat"] = int(bool(t["norm"]) and prev is not None and t["norm"] == prev["norm"])
        t["repeat_next"] = int(bool(t["norm"]) and nxt is not None and t["norm"] == nxt["norm"])


def _seg_no(segment_id: str) -> int | None:
    tail = (segment_id or "").rsplit("_", 1)[-1]
    return int(tail) if tail.isdigit() else None


def table_runs(rows: list[dict]) -> list[tuple[list[dict], list[dict]]]:
    """Annotation-table rows -> [(tokens, rows)] runs of continuous speech.

    The tables hold sampled segments, so two neighbouring rows can be minutes apart in the
    lecture. A new run starts at every new recording and wherever the next segment is not the
    directly following one, so pause features never span a hole. Inside a run the tokens get
    exactly the features clean_video.py computes on a full video."""
    runs, cur, prev = [], [], None
    for r in rows:
        if prev is not None:
            a, b = _seg_no(prev.get("segment_id", "")), _seg_no(r.get("segment_id", ""))
            new_seg = prev.get("segment_id") != r.get("segment_id")
            jump = new_seg and (a is None or b is None or b != a + 1)
            if r["video_id"] != prev["video_id"] or jump:
                runs.append(cur)
                cur = []
        cur.append(r)
        prev = r
    if cur:
        runs.append(cur)
    out = []
    for part in runs:
        toks = [{"word": r["word"], "start": float(r["start"]), "end": float(r["end"]),
                 "prob": float(r.get("prob") or 0)} for r in part]
        add_features(toks)
        out.append((toks, part))
    return out
