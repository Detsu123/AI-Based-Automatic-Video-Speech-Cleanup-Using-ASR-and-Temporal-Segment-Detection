"""End-to-end: video in -> cleaned video out (+ edit report). Rule baseline, or the trained model.

Usage:
    python clean_video.py lecture.mp4                         # -> lecture_clean.mp4
    python clean_video.py lecture.mp4 --dry-run               # report only, no video
    python clean_video.py lecture.mp4 --threshold 0.9         # cut less
    python clean_video.py lecture.mp4 --max-pause 0.8 --keep-pause 0.25
    python clean_video.py lecture.mp4 --cut-gaps              # also cut untranscribed sounds (riskier)
    python clean_video.py lecture.mp4 --classifier models/xlmr   # trained model (threshold from its val tuning)

Whisper runs ONCE per video: words are cached in <input>_clean_work/words.json, so trying other
thresholds/pause settings takes seconds. Delete the work folder to re-transcribe.

Outputs in <output>_work/: report.txt (human readable), report.json, tokens.csv (every token
with features, p_remove, reason, removed yes/no).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

import soundfile as sf

from asr import BACKENDS, DEFAULT_PROMPT
from baseline import score
from decide import decide
from download import to_wav
from edit import probe, render
from features import GAP, build_tokens
from segment import build_chunks, vad_silero


def ts(sec: float) -> str:
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{int(h):02d}:{int(m):02d}:{s:06.3f}"


def transcribe(audio_path: Path, args, log) -> dict:
    wav, sr = sf.read(audio_path, dtype="float32")
    total = len(wav) / sr
    log("[1/4] VAD ...")
    speech = vad_silero(wav, sr)
    chunks = build_chunks(speech, wav, sr, total, 10.0, 30.0, 4.0, 0.5)
    log(f"[2/4] Whisper ({args.model}): {len(chunks)} хэсэг ...")
    asr = BACKENDS[args.backend](args.model, args.device, args.compute_type)
    prompt = None if args.no_prompt else DEFAULT_PROMPT
    words, t0 = [], time.time()
    for k, (a, b) in enumerate(chunks, start=1):
        segs = asr(wav[int(a * sr):int(b * sr)], "mn", prompt, 5)
        for s in segs:
            for w in s["words"]:
                words.append({"word": w["word"], "start": round(a + w["start"], 3),
                              "end": round(a + w["end"], 3), "prob": w["prob"]})
        if k % 20 == 0 or k == len(chunks):
            log(f"      {k}/{len(chunks)}  ({b / max(1e-6, time.time() - t0):.1f}x realtime)")
    return {"model": args.model, "prompt": prompt, "duration": total,
            "speech": [[round(a, 3), round(b, 3)] for a, b in speech], "words": words}


ARGS = [  # (flag, kwargs) - shared by the CLI and the web UI, so both offer the same knobs
    ("--backend", {"choices": sorted(BACKENDS), "default": "faster"}),
    ("--model", {"default": "large-v3"}),
    ("--device", {"default": "auto"}),
    ("--compute-type", {"default": "auto"}),
    ("--no-prompt", {"action": "store_true"}),
    ("--no-hybrid", {"action": "store_true",
                     "help": "--classifier-тэй: давталтыг ч загвараар шийднэ (анхдагчаар дүрмээр)"}),
    ("--classifier", {"help": "train.py-ийн загварын хавтас (жишээ models/xlmr); үгүй бол дүрмийн baseline"}),
    ("--threshold", {"type": float, "default": None,
                     "help": "анхдагч: baseline 0.75, загвар бол val дээр тааруулсан утга"}),
    ("--max-pause", {"type": float, "default": 1.0, "help": "үүнээс урт завсрыг богиносгоно (сек)"}),
    ("--keep-pause", {"type": float, "default": 0.3, "help": "богиносгосон завсрын урт (сек)"}),
    ("--min-cut", {"type": float, "default": 0.2}),
    ("--max-remove", {"type": float, "default": 0.25}),
    ("--cut-gaps", {"action": "store_true", "help": "Whisper бичээгүй дуу авиаг ч тайрах"}),
    ("--force", {"action": "store_true", "help": "үгийн тайралт 25%%-иас их байсан ч тайрна"}),
    ("--dry-run", {"action": "store_true", "help": "зөвхөн тайлан, видео гаргахгүй"}),
]


def defaults() -> argparse.Namespace:
    """The CLI's defaults as a plain object, for callers that are not the CLI (app.py)."""
    ns = argparse.Namespace(input="", output=None)
    for flag, kw in ARGS:
        name = flag.lstrip("-").replace("-", "_")
        setattr(ns, name, kw.get("default", False if kw.get("action") == "store_true" else None))
    return ns


def clean(args, log=print, transcribe_fn=None) -> dict:
    """One video in, one cleaned video out. Returns everything the report needs.

    transcribe_fn(audio_path, args, log) -> dict lets a caller inject its own ASR (tests).
    Raises RuntimeError when the cut is refused as too large; the caller decides what to say.
    """
    src = Path(args.input).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f"файл олдсонгүй: {src}")
    out = Path(args.output).expanduser().resolve() if args.output else src.with_name(f"{src.stem}_clean.mp4")
    work = out.with_name(out.stem + "_work")
    work.mkdir(parents=True, exist_ok=True)

    # Whisper cache belongs to the INPUT, so "-o other.mp4" with new settings reuses it
    cache_dir = src.with_name(f"{src.stem}_clean_work")
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache = cache_dir / "words.json"
    data = json.loads(cache.read_text(encoding="utf-8")) if cache.exists() else None
    if data and data.get("model") != args.model:
        data = None
    if data:
        log(f"[1-2/4] {cache.name}-ээс уншлаа (Whisper дахин ажиллуулахгүй)")
    else:
        audio = cache_dir / "audio16k.wav"
        to_wav(src, audio, None, None)
        data = (transcribe_fn or transcribe)(audio, args, log)
        cache.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    total = probe(src)["duration"]

    toks = build_tokens(data["words"], [tuple(x) for x in data["speech"]])
    threshold = args.threshold
    if args.classifier:
        from classifier import Scorer
        model_dir = Path(args.classifier).expanduser()
        if not model_dir.is_absolute() and not model_dir.exists():
            model_dir = Path(os.environ.get("MNSC_ROOT", ".")) / model_dir
        log(f"[3/4] загвар ({model_dir.name}) + шийдвэр ...")
        scorer = Scorer(model_dir)
        scorer.score(toks, hybrid=not args.no_hybrid)
        if threshold is None:
            threshold = scorer.threshold
    else:
        log("[3/4] baseline + шийдвэр ...")
        score(toks, cut_gaps=args.cut_gaps)
    if threshold is None:
        threshold = 0.75
    res = decide(toks, total, threshold, args.max_pause, args.keep_pause, args.min_cut, args.max_remove)
    removed_ids = {id(t) for c in res["cuts"] for t in c["tokens"]}

    with open(work / "tokens.csv", "w", newline="", encoding="utf-8") as f:
        cols = ["word", "start", "end", "duration", "pause_before", "pause_after", "prob", "is_gap",
                "is_filler", "is_repeat", "repeat_next", "is_discourse", "p_remove", "reason", "removed"]
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for t in toks:
            w.writerow({**t, "removed": int(id(t) in removed_ids)})

    by_reason: Counter = Counter()
    lines = [f"Эх файл: {src.name}", f"Урт: {ts(total)}",
             f"Тайрах: {len(res['cuts'])} хэсэг, {res['removed_sec']:.1f} сек ({res['ratio']:.1%}; "
             f"үгийн тайралт {res['word_ratio']:.1%}, бусад нь завсар богиносгосон)",
             f"Үр дүн: {ts(total - res['removed_sec'])}", f"Тохиргоо: {res['params']}",
             f"200 мс-ээс богино тул хасаагүй: {res['dropped_micro']}", ""]
    for c in res["cuts"]:
        for r in c["reason"].split("+"):
            by_reason[r] += 1
        words = " ".join(t["word"] for t in c["tokens"]) or "(чимээгүй)"
        lines.append(f"{ts(c['start'])} - {ts(c['end'])}  ({c['end'] - c['start']:.2f}s)  {c['reason']:<18} {words}")
    not_cut = [t for t in toks if t["word"] == GAP and t["p_remove"] < threshold and 0.15 <= t["duration"] <= 1.2]
    lines += ["", f"Тайраагүй <GAP> (Whisper бичээгүй дуу, --cut-gaps-аар тайрна): {len(not_cut)}"]
    (work / "report.txt").write_text("\n".join(lines), encoding="utf-8")
    report = {**{k: v for k, v in res.items() if k != "cuts"}, "source": str(src), "duration": total,
              "cuts": [{"start": c["start"], "end": c["end"], "reason": c["reason"],
                        "words": [t["word"] for t in c["tokens"]]} for c in res["cuts"]],
              "by_reason": dict(by_reason), "threshold": threshold, "uncut_gaps": len(not_cut)}
    (work / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")

    log("\n".join(lines[:6]))
    log("Шалтгаанаар: " + ", ".join(f"{k} {v}" for k, v in by_reason.most_common()))
    log(f"-> {work / 'report.txt'}")
    out_info = {"source": src, "output": None, "work": work, "res": res, "report": report,
                "text": "\n".join(lines), "by_reason": dict(by_reason), "total": total,
                "threshold": threshold, "n_tokens": len(toks)}
    if res["refused"] and not args.force:
        raise RuntimeError(f"үгийн {res['word_ratio']:.0%}-ийг тайрах гэж байна (> {args.max_remove:.0%}). "
                           "Энэ нь ихэвчлэн ASR алдааг илтгэнэ, тиймээс тайрсангүй. Тайланг "
                           "шалгаад босгыг ихэсгэнэ үү, эсвэл хязгаарыг зөвшөөрөх тохиргоог асаана уу.")
    if args.dry_run:
        return out_info
    log(f"[4/4] FFmpeg: {out.name} ...")
    render(src, out, res["cuts"], log=log)
    out_info["output"] = out
    out_info["output_duration"] = probe(out)["duration"]
    log(f"-> {out}  ({ts(out_info['output_duration'])})")
    return out_info


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("input")
    p.add_argument("-o", "--output")
    for flag, kw in ARGS:
        p.add_argument(flag, **kw)
    args = p.parse_args()
    try:
        clean(args)
    except (FileNotFoundError, RuntimeError) as e:
        sys.exit(f"[!] {e}")


if __name__ == "__main__":
    main()
