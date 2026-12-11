"""Step 7: build the word-level annotation tables (one CSV per speaker).

Usage:
    python build_labels.py                       # default plan (see below)
    python build_labels.py --train-min 15 --val-min 20
    python build_labels.py --force               # rebuild (overwrites unedited tables only, see below)

Plan (2-3 h of annotation is realistic; 10 h is not):
    test  speakers : EVERY segment            (the final numbers come from here)
    val   speakers : --val-min minutes each    (threshold tuning)
    train speakers : --train-min minutes each  (one contiguous stretch, seed 0)

Output: data/labeled/todo/SPKxx.csv  + data/labeled/todo/audacity/<recording>_words.txt
Columns (first 7 are the project's annotation schema):
    video_id speaker_id word start end pause_before label | segment_id split idx
    seg_start seg_end prob is_repeat suggest note
- label is pre-filled KEEP: change ONLY the words to remove (FILLER, REPEAT, FALSE_START, DISCOURSE).
- <GAP> rows: VAD heard speech but Whisper wrote no word there. Listen: if it is аан/өө,
  set label=FILLER (and write what you hear in `note`); otherwise leave KEEP.
- suggest: automatic hint only (FILLER?, REPEAT?, DISCOURSE?, GAP?). Never trust it blindly.
- start/end are seconds in the FULL recording (data/wav16k/<video_id>.wav);
  seg_start/seg_end are seconds inside the segment WAV.
A table you already started editing (any label != KEEP) is never overwritten.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict

import soundfile as sf

from check_asr import DISCOURSE, FILLER_RE, merge, norm, speech_gaps
from common import Paths, add_root_arg, read_csv, write_csv
from segment import vad_silero

COLUMNS = ["video_id", "speaker_id", "word", "start", "end", "pause_before", "label",
           "segment_id", "split", "idx", "seg_start", "seg_end", "prob", "is_repeat", "suggest", "note"]
LABELS = {"KEEP", "FILLER", "REPEAT", "FALSE_START", "DISCOURSE"}


def plan(segs: list[dict], train_min: float, val_min: float) -> list[dict]:
    """Pick which segments get annotated. Contiguous stretches keep the context natural."""
    rng = random.Random(0)
    by_spk = defaultdict(list)
    for s in segs:
        by_spk[s["speaker_id"]].append(s)
    chosen = []
    for spk in sorted(by_spk):
        rows = sorted(by_spk[spk], key=lambda s: (s["recording_id"], float(s["start_sec"])))
        split = rows[0].get("split", "")
        if split == "test" or not split:
            chosen += rows
            continue
        budget = 60 * (val_min if split == "val" else train_min)
        total = sum(float(s["duration_sec"]) for s in rows)
        if total <= budget:
            chosen += rows
            continue
        # random start such that a contiguous run of `budget` seconds fits
        cum, starts = 0.0, []
        for i, s in enumerate(rows):
            if total - cum >= budget:
                starts.append(i)
            cum += float(s["duration_sec"])
        i, acc = rng.choice(starts), 0.0
        while i < len(rows) and acc < budget:
            chosen.append(rows[i])
            acc += float(rows[i]["duration_sec"])
            i += 1
    return chosen


def rows_for_segment(paths: Paths, seg: dict, js: dict, gaps: bool) -> list[dict]:
    off = float(seg["start_sec"])
    words = [w for s in js["segments"] for w in s["words"] if w["word"].strip()]
    out = [{"word": w["word"], "s": w["start"], "e": w["end"], "prob": w["prob"]} for w in words]
    if gaps:
        wav, sr = sf.read(paths.abs(seg["wav_path"]), dtype="float32")
        speech = merge(vad_silero(wav, sr))
        padded = merge([(max(0.0, w["start"] - 0.1), w["end"] + 0.1) for w in words if w["end"] > w["start"]])
        out += [{"word": "<GAP>", "s": a, "e": b, "prob": ""} for a, b in speech_gaps(speech, padded)]
    out.sort(key=lambda r: r["s"])
    return [{
        "video_id": seg["recording_id"], "speaker_id": seg["speaker_id"], "word": r["word"],
        "start": round(off + r["s"], 3), "end": round(off + r["e"], 3), "label": "KEEP",
        "segment_id": seg["segment_id"], "split": seg.get("split", ""),
        "seg_start": round(r["s"], 3), "seg_end": round(r["e"], 3), "prob": r["prob"], "note": "",
    } for r in out]


def add_features(rows: list[dict]) -> None:
    """pause_before / is_repeat / suggest, computed across the whole recording in time order."""
    prev_end, prev_tok, prev_vid = None, None, None
    toks = [norm(r["word"]) if r["word"] != "<GAP>" else "" for r in rows]
    for i, r in enumerate(rows):
        if r["video_id"] != prev_vid:
            prev_end, prev_tok, prev_vid = None, None, r["video_id"]
        r["idx"] = i + 1
        r["pause_before"] = round(max(0.0, r["start"] - prev_end), 3) if prev_end is not None else ""
        tok = toks[i]
        r["is_repeat"] = int(bool(tok) and tok == prev_tok)
        nxt = toks[i + 1] if i + 1 < len(rows) and rows[i + 1]["video_id"] == r["video_id"] else None
        if r["word"] == "<GAP>":
            r["suggest"] = "GAP?"
        elif FILLER_RE.match(tok):
            r["suggest"] = "FILLER?"
        elif tok and tok == nxt:  # keep the LAST of a repetition, so the earlier ones are candidates
            r["suggest"] = "REPEAT?"
        elif tok in DISCOURSE:
            r["suggest"] = "DISCOURSE?"
        else:
            r["suggest"] = ""
        prev_end = max(prev_end or 0.0, r["end"])
        if tok:
            prev_tok = tok


def started(path) -> bool:
    return path.exists() and any(r.get("label", "KEEP") != "KEEP" for r in read_csv(path))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_root_arg(p)
    p.add_argument("--train-min", type=float, default=10, help="train хүн тус бүрээс тэмдэглэх минут")
    p.add_argument("--val-min", type=float, default=15, help="val хүн тус бүрээс тэмдэглэх минут")
    p.add_argument("--no-gaps", action="store_true", help="<GAP> мөр нэмэхгүй (VAD ажиллуулахгүй, хурдан)")
    p.add_argument("--force", action="store_true", help="эхлээгүй хүснэгтийг дахин үүсгэх")
    args = p.parse_args()

    paths = Paths(args.root).ensure()
    segs = [s for s in read_csv(paths.segments_csv) if s.get("asr_path")]
    if not segs:
        raise SystemExit("[!] ASR хийгдсэн сегмент алга. Эхлээд asr.py ажиллуулна уу.")
    if not any(s.get("split") for s in segs):
        print("[!] split хоосон байна: split.py ажиллуулаагүй бол бүх хүнийг бүтнээр нь авна.")
    todo_dir = paths.labeled / "todo"
    aud_dir = todo_dir / "audacity"
    aud_dir.mkdir(parents=True, exist_ok=True)

    chosen = plan(segs, args.train_min, args.val_min)
    by_spk = defaultdict(list)
    for s in chosen:
        by_spk[s["speaker_id"]].append(s)

    print(f"{'speaker':8} {'split':6} {'мин':>5} {'үг':>6} {'GAP':>5} {'FILLER?':>8} {'REPEAT?':>8}")
    tot_min = tot_words = 0
    for spk in sorted(by_spk):
        out = todo_dir / f"{spk}.csv"
        if out.exists() and (started(out) or not args.force):
            print(f"{spk:8} [skip] {paths.rel(out)} аль хэдийн байна"
                  + (" (тэмдэглэж эхэлсэн тул хөндөхгүй)" if started(out) else " (--force-оор дахин үүсгэнэ)"))
            continue
        rows = []
        for seg in sorted(by_spk[spk], key=lambda s: (s["recording_id"], float(s["start_sec"]))):
            js = json.loads(paths.abs(seg["asr_path"]).read_text(encoding="utf-8"))
            rows += rows_for_segment(paths, seg, js, gaps=not args.no_gaps)
        add_features(rows)
        write_csv(out, rows, COLUMNS)
        for vid in sorted({r["video_id"] for r in rows}):
            with open(aud_dir / f"{vid}_words.txt", "w", encoding="utf-8") as f:
                for r in rows:
                    if r["video_id"] == vid:
                        f.write(f"{r['start']:.3f}\t{r['end']:.3f}\t{r['idx']}:{r['word']}\n")
        minutes = sum(float(s["duration_sec"]) for s in by_spk[spk]) / 60
        n_words = sum(r["word"] != "<GAP>" for r in rows)
        cnt = lambda k: sum(r["suggest"] == k for r in rows)  # noqa: E731
        tot_min += minutes
        tot_words += n_words
        print(f"{spk:8} {by_spk[spk][0].get('split', '') or '-':6} {minutes:5.1f} {n_words:6d} "
              f"{cnt('GAP?'):5d} {cnt('FILLER?'):8d} {cnt('REPEAT?'):8d}")
    if tot_words:
        print(f"НИЙТ: {tot_min / 60:.2f} цаг, {tot_words} үг "
              f"(~{tot_words / 3000:.0f}-{tot_words / 2000:.0f} цагийн тэмдэглэгээ)")
    print(f"\n-> {paths.rel(todo_dir)}/SPKxx.csv  (label баганыг л засна: {', '.join(sorted(LABELS))})")
    print(f"-> {paths.rel(aud_dir)}/ : Audacity-д data/wav16k/<video_id>.wav нээгээд "
          "File > Import > Labels -аар <video_id>_words.txt оруулна (idx:үг гэж харагдана).")


if __name__ == "__main__":
    main()
