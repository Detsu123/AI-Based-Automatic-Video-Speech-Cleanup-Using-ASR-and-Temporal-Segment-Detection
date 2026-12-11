"""Step 4: dataset report + data/manifest/metadata.json (dataset card).

Usage:
    python report.py --root /content/drive/MyDrive/mn_speech_cleanup

Run any time: shows progress toward the 8 h / 10 speaker target, consent status,
and per-speaker/per-split hours. Does not modify audio.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
from collections import defaultdict

from common import SAMPLE_RATE, Paths, add_root_arg, fmt_h, read_csv

TARGET_HOURS, TARGET_SPEAKERS = 8.0, 10


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_root_arg(p)
    args = p.parse_args()
    paths = Paths(args.root).ensure()

    recs = read_csv(paths.recordings_csv)
    segs = read_csv(paths.segments_csv)
    srcs = read_csv(paths.sources_csv)

    spk = defaultdict(lambda: {"gender": "", "age_group": "", "consent": set(), "recordings": 0,
                               "raw_sec": 0.0, "seg_sec": 0.0, "speech_sec": 0.0, "segments": 0,
                               "split": ""})
    for r in recs:
        d = spk[r["speaker_id"]]
        d["gender"], d["age_group"] = r["gender"], r["age_group"]
        d["consent"].add(r["consent"] or "pending")
        d["recordings"] += 1
        d["raw_sec"] += float(r["duration_sec"] or 0)
        d["split"] = r.get("split", "")
    for s in segs:
        d = spk[s["speaker_id"]]
        d["seg_sec"] += float(s["duration_sec"])
        d["speech_sec"] += float(s["speech_sec"] or 0)
        d["segments"] += 1

    print(f"{'speaker':8} {'хүйс':4} {'нас':6} {'бич':>3} {'түүхий':>8} {'сегмент':>8} {'тоо':>5} "
          f"{'split':6} consent")
    for k in sorted(spk):
        d = spk[k]
        print(f"{k:8} {d['gender']:4} {d['age_group']:6} {d['recordings']:>3} {fmt_h(d['raw_sec']):>8} "
              f"{fmt_h(d['seg_sec']):>8} {d['segments']:>5} {d['split'] or '-':6} {','.join(sorted(d['consent']))}")

    raw = sum(d["raw_sec"] for d in spk.values())
    seg = sum(d["seg_sec"] for d in spk.values())
    print(f"\nНИЙТ: {len(spk)}/{TARGET_SPEAKERS} хүн, түүхий {fmt_h(raw)}, сегментэд {fmt_h(seg)} "
          f"/ зорилт {TARGET_HOURS:.0f}:00:00 ({seg / 3600 / TARGET_HOURS:.0%})")
    by_split = defaultdict(float)
    for d in spk.values():
        by_split[d["split"] or "(хуваагдаагүй)"] += d["seg_sec"]
    for s, sec in sorted(by_split.items()):
        print(f"  {s:14} {fmt_h(sec)}  {sec / seg:.0%}" if seg else "")
    pending = [k for k, d in spk.items() if "yes" not in d["consent"]]
    if pending:
        print(f"\n[!] Зөвшөөрөл баталгаажаагүй: {', '.join(sorted(pending))} "
              "(consent=yes болгохын өмнө нийтэд гаргахгүй)")
    pending_src = {r["speaker_id"] for r in srcs} - set(spk)
    if pending_src:
        print(f"[i] sources.csv-д байгаа ч татагдаагүй: {', '.join(sorted(pending_src))}")

    vads = sorted({s["vad"] for s in segs})
    lens = [float(s["duration_sec"]) for s in segs]
    meta = {
        "name": "mn-spontaneous-lecture-speech",
        "purpose": "Research only: Mongolian video speech cleanup (ASR + temporal segment detection).",
        "generated_at": dt.datetime.now().isoformat(timespec="seconds"),
        "audio": {"sample_rate": SAMPLE_RATE, "channels": 1, "encoding": "PCM_16", "format": "wav"},
        "segmentation": {"vad": vads, "min_sec": round(min(lens), 2) if lens else None,
                         "max_sec": round(max(lens), 2) if lens else None,
                         "mean_sec": round(sum(lens) / len(lens), 2) if lens else None,
                         "count": len(segs)},
        "target": {"hours": TARGET_HOURS, "speakers": TARGET_SPEAKERS, "split": "70/15/15 speaker-disjoint"},
        "totals": {"speakers": len(spk), "recordings": len(recs), "raw_hours": round(raw / 3600, 3),
                   "segmented_hours": round(seg / 3600, 3)},
        "splits": {s: round(v / 3600, 3) for s, v in by_split.items()},
        "speakers": {k: {"gender": d["gender"], "age_group": d["age_group"], "split": d["split"],
                         "recordings": d["recordings"], "segments": d["segments"],
                         "hours": round(d["seg_sec"] / 3600, 3),
                         "speech_hours": round(d["speech_sec"] / 3600, 3),
                         "consent": sorted(d["consent"])} for k, d in sorted(spk.items())},
        "files": {"recordings": paths.rel(paths.recordings_csv), "segments": paths.rel(paths.segments_csv),
                  "splits": paths.rel(paths.splits)},
        "privacy": "speaker_id is anonymised (SPKxx). Real names/titles live only in data/_private/.",
    }
    paths.metadata_json.write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print(f"\n-> {paths.rel(paths.metadata_json)}")


if __name__ == "__main__":
    main()
