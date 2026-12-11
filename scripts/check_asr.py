"""Step 6: is the Whisper output good enough to build on? (run after asr.py)

Usage:
    python check_asr.py                      # main output in data/asr/
    python check_asr.py --tag mn-medium      # an experiment from asr.py --tag
    python check_asr.py --audacity 5         # + 5 segments to inspect by ear in Audacity

What it measures per segment (silero-vad is used as an independent reference):
  filler/min        аан, өө, ммм ... actually written by Whisper. ~0 means Whisper drops them.
  missed speech %   speech (per VAD) with no word on it. High = dropped words/fillers.
  word-in-silence % word time that falls in VAD silence. High = timestamps drift.
  bad timestamps    words of ~0 s or > 2 s, or out of order.
  hallucination     the same word 4+ times in a row, or the prompt echoed back.

Outputs: data/asr/_check/<tag or main>/segments.csv, summary.json, audacity/.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import shutil
from collections import defaultdict

import numpy as np
import soundfile as sf

from common import Paths, add_root_arg, read_csv, write_csv
from segment import vad_silero

FILLER_RE = re.compile(r"^(а{2,}н*|а+н{2,}|ө{2,}|э{2,}м*|э+м{2,}|м{2,}|хм+|ы{2,}|а+м{2,}|ө+м{2,})$")
DISCOURSE = {"за", "тэгээд", "нөгөө", "ингээд", "тэгэхээр", "энэ"}
PUNCT = re.compile(r"[^\w-]+", re.UNICODE)

COLUMNS = ["segment_id", "speaker_id", "duration_sec", "n_words", "words_per_min", "fillers",
           "fillers_per_min", "discourse", "missed_speech_pct", "word_in_silence_pct",
           "bad_timestamps", "max_repeat", "prompt_echo", "text"]


def norm(w: str) -> str:
    return PUNCT.sub("", w.lower())


def interval_overlap(a: list[tuple[float, float]], b: list[tuple[float, float]]) -> float:
    """Total length of the intersection of two sorted interval lists."""
    i = j = 0
    tot = 0.0
    while i < len(a) and j < len(b):
        lo, hi = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if hi > lo:
            tot += hi - lo
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return tot


def merge(iv: list[tuple[float, float]]) -> list[tuple[float, float]]:
    out: list[list[float]] = []
    for s, e in sorted(iv):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return [(s, e) for s, e in out]


def speech_gaps(speech: list[tuple[float, float]], padded_words: list[tuple[float, float]],
                min_len: float = 0.3) -> list[tuple[float, float]]:
    """Speech stretches >= min_len with no word on them: candidates for dropped fillers/words."""
    missed: list[tuple[float, float]] = []
    for s, e in speech:
        cur = s
        for ws, we in padded_words:
            if we <= cur or ws >= e:
                continue
            if ws - cur >= min_len:
                missed.append((cur, ws))
            cur = max(cur, we)
        if e - cur >= min_len:
            missed.append((cur, e))
    return missed


def analyse(js: dict, wav: np.ndarray, sr: int) -> tuple[dict, list[tuple[float, float]]]:
    words = [w for s in js["segments"] for w in s["words"]]
    dur = js["duration_sec"]
    toks = [norm(w["word"]) for w in words]
    fillers = sum(bool(FILLER_RE.match(t)) for t in toks)
    discourse = sum(t in DISCOURSE for t in toks)

    bad = 0
    prev_end = 0.0
    for w in words:
        d = w["end"] - w["start"]
        if d <= 0.02 or d > 2.0 or w["start"] < prev_end - 0.05 or w["end"] > dur + 0.1:
            bad += 1
        prev_end = max(prev_end, w["end"])

    max_rep, run = 0, 0
    for a, b in zip([""] + toks, toks):
        run = run + 1 if a == b and b else 1
        max_rep = max(max_rep, run)

    speech = merge(vad_silero(wav, sr))
    word_iv = merge([(w["start"], w["end"]) for w in words if w["end"] > w["start"]])
    padded = merge([(max(0.0, s - 0.1), e + 0.1) for s, e in word_iv])
    speech_len = sum(e - s for s, e in speech)
    word_len = sum(e - s for s, e in word_iv)
    covered = interval_overlap(speech, padded)
    in_speech = interval_overlap(word_iv, speech)

    missed = speech_gaps(speech, padded)

    prompt = (js.get("prompt") or "").strip()
    row = {
        "segment_id": js["segment_id"], "speaker_id": js["speaker_id"], "duration_sec": round(dur, 2),
        "n_words": len(words), "words_per_min": round(len(words) / dur * 60, 1) if dur else 0,
        "fillers": fillers, "fillers_per_min": round(fillers / dur * 60, 2) if dur else 0,
        "discourse": discourse,
        "missed_speech_pct": round(100 * (1 - covered / speech_len), 1) if speech_len else 0.0,
        "word_in_silence_pct": round(100 * (1 - in_speech / word_len), 1) if word_len else 0.0,
        "bad_timestamps": bad, "max_repeat": max_rep,
        "prompt_echo": int(bool(prompt) and prompt[:20] in js.get("text", "")),
        "text": js.get("text", "")[:300],
    }
    return row, missed


def write_audacity(dst_dir, seg_id: str, wav_src, js: dict, missed) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(wav_src, dst_dir / f"{seg_id}.wav")
    with open(dst_dir / f"{seg_id}_words.txt", "w", encoding="utf-8") as f:
        for s in js["segments"]:
            for w in s["words"]:
                f.write(f"{w['start']:.3f}\t{w['end']:.3f}\t{w['word']} ({w['prob']:.2f})\n")
    with open(dst_dir / f"{seg_id}_missed.txt", "w", encoding="utf-8") as f:
        for s, e in missed:
            f.write(f"{s:.3f}\t{e:.3f}\t??\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_root_arg(p)
    p.add_argument("--tag", default="", help="asr.py --tag-аар хийсэн туршилт")
    p.add_argument("--audacity", type=int, default=0, help="Audacity-д сонсох N сегмент гаргах")
    args = p.parse_args()

    paths = Paths(args.root).ensure()
    src = paths.asr / "_compare" / args.tag if args.tag else paths.asr
    files = sorted(f for f in src.rglob("*.json") if "_compare" not in f.relative_to(src).parts
                   and "_check" not in f.relative_to(src).parts)
    if not files:
        raise SystemExit(f"[!] {src}-д ASR JSON алга. Эхлээд asr.py ажиллуулна уу.")
    segs = {r["segment_id"]: r for r in read_csv(paths.segments_csv)}
    out_dir = paths.asr / "_check" / (args.tag or "main")

    rng = random.Random(0)
    pick = set(f.stem for f in rng.sample(files, min(args.audacity, len(files))))
    rows = []
    for f in files:
        js = json.loads(f.read_text(encoding="utf-8"))
        wav_path = paths.abs(segs[js["segment_id"]]["wav_path"])
        wav, sr = sf.read(wav_path, dtype="float32")
        row, missed = analyse(js, wav, sr)
        rows.append(row)
        if js["segment_id"] in pick:
            write_audacity(out_dir / "audacity", js["segment_id"], wav_path, js, missed)
    write_csv(out_dir / "segments.csv", rows, COLUMNS)

    def agg(rs: list[dict]) -> dict:
        dur = sum(r["duration_sec"] for r in rs)
        n = sum(r["n_words"] for r in rs)
        w = lambda k: sum(r[k] * r["duration_sec"] for r in rs) / dur if dur else 0  # noqa: E731
        return {"segments": len(rs), "minutes": round(dur / 60, 1),
                "words_per_min": round(n / dur * 60, 1) if dur else 0,
                "fillers_per_min": round(sum(r["fillers"] for r in rs) / dur * 60, 2) if dur else 0,
                "missed_speech_pct": round(w("missed_speech_pct"), 1),
                "word_in_silence_pct": round(w("word_in_silence_pct"), 1),
                "bad_timestamp_pct": round(100 * sum(r["bad_timestamps"] for r in rs) / n, 1) if n else 0,
                "hallucinated_segments": sum(r["max_repeat"] >= 4 or r["prompt_echo"] for r in rs)}

    by_spk = defaultdict(list)
    for r in rows:
        by_spk[r["speaker_id"]].append(r)
    summary = {"tag": args.tag or "main", "overall": agg(rows),
               "speakers": {k: agg(v) for k, v in sorted(by_spk.items())}}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))

    hdr = f"{'':8} {'сег':>4} {'мин':>5} {'үг/мин':>7} {'filler/мин':>10} {'орхисон%':>9} {'чимээгүйд%':>10} {'буруу ts%':>9} {'халлюц':>6}"
    print(hdr)
    for k, a in list(summary["speakers"].items()) + [("НИЙТ", summary["overall"])]:
        print(f"{k:8} {a['segments']:>4} {a['minutes']:>5} {a['words_per_min']:>7} {a['fillers_per_min']:>10} "
              f"{a['missed_speech_pct']:>9} {a['word_in_silence_pct']:>10} {a['bad_timestamp_pct']:>9} "
              f"{a['hallucinated_segments']:>6}")

    o = summary["overall"]
    print("\nДүгнэлт (ойролцоо босго):")
    print("  filler бичигдэж байна" if o["fillers_per_min"] >= 1 else
          "  [!] filler бараг бичигдэхгүй байна (<1/мин) -> Whisper аан/өө-г хасаж байна")
    print("  орхисон яриа бага" if o["missed_speech_pct"] < 10 else
          f"  [!] VAD яриа гэсэн хэсгийн {o['missed_speech_pct']}% дээр үг алга -> орхигдсон үг/filler")
    print("  timestamp яриатай давхцаж байна" if o["word_in_silence_pct"] < 15 else
          f"  [!] үгийн цагийн {o['word_in_silence_pct']}% чимээгүй хэсэгт -> timestamp хазайж байна")
    if o["hallucinated_segments"]:
        print(f"  [!] {o['hallucinated_segments']} сегментэд давталт/prompt-ийн цуурай (CSV-с шалгана уу)")
    print(f"\n-> {paths.rel(out_dir)}/segments.csv, summary.json")
    if pick:
        print(f"-> {paths.rel(out_dir / 'audacity')}/ : Audacity-д WAV-аа нээгээд "
              "File > Import > Labels... -аар *_words.txt ба *_missed.txt-г оруулна.")


if __name__ == "__main__":
    main()
