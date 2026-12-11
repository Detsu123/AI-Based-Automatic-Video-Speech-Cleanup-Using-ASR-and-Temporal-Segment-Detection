"""Stage 8: how reliable is the transcription, WITHOUT a human reference transcript.

WER and CER need a reference: a text of what was really said, written by a person who listened.
Nobody has written one for this data, and a reference invented from Whisper's own output would
measure nothing (its WER against itself is 0 by construction). So this script reports what CAN
be measured without one:

  1. Inter-model disagreement. Two Whisper models transcribe the same segments; the CER between
     them is a lower bound on the error of both. Where two independent systems disagree, at least
     one is wrong. 40% disagreement cannot mean 5% error.
  2. Model confidence. The mean word probability Whisper itself reports, per speaker.
  3. Coverage. Share of VAD speech with no word written (words Whisper dropped), and words whose
     timestamps fall inside silence (from check_asr.py).

Reported as "transcription reliability indicators", never as WER. If a real WER number is wanted,
a person must transcribe a few minutes per test speaker by ear; then this script's --reference
mode scores against it.

Usage:
    python asr.py --tag medium --model medium --sample 20     # the second opinion, ~minutes
    python asr_quality.py --tag medium                        # the report
    python asr_quality.py --reference refs/                   # if a human reference exists
                                                              # (refs/<segment_id>.txt)
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from pathlib import Path

from common import Paths, add_root_arg, read_csv

PUNCT = re.compile(r"[^\w\s]+", re.UNICODE)


def norm_text(s: str) -> str:
    return " ".join(PUNCT.sub(" ", (s or "").lower()).split())


def edit_distance(a: list, b: list) -> int:
    if not a:
        return len(b)
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, y in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y))
        prev = cur
    return prev[-1]


def rate(ref: str, hyp: str, unit: str) -> tuple[float, int]:
    r = list(ref) if unit == "char" else ref.split()
    h = list(hyp) if unit == "char" else hyp.split()
    return (edit_distance(r, h) / len(r) if r else 0.0), len(r)


def load_run(paths: Paths, tag: str) -> dict[str, dict]:
    base = paths.asr / "_compare" / tag if tag and tag != "main" else paths.asr
    if not base.is_dir():
        sys.exit(f"[!] {paths.rel(base)} алга. Эхлээд: python asr.py --tag {tag} --model medium --sample 20")
    out = {}
    for f in base.rglob("*.json"):
        parts = f.relative_to(base).parts
        if "_compare" in parts or "_check" in parts:
            continue
        js = json.loads(f.read_text(encoding="utf-8"))
        out[js["segment_id"]] = js
    return out


def text_of(js: dict) -> str:
    if js.get("text"):
        return norm_text(js["text"])
    return norm_text(" ".join(w["word"] for w in js.get("words", [])))


def pick_refs(paths: Paths, main_run: dict, seg_split: dict, n: int, out_dir: Path) -> None:
    """Prepare empty files for a human reference: the only honest way to a real WER."""
    import random
    out_dir.mkdir(parents=True, exist_ok=True)
    by_spk: dict[str, list[str]] = {}
    for sid in main_run:
        split, spk = seg_split.get(sid, ("", ""))
        if split == "test":
            by_spk.setdefault(spk, []).append(sid)
    if not by_spk:
        sys.exit("[!] test сегмент алга (segments.csv-гүй бол split мэдэгдэхгүй)")
    rnd = random.Random(0)
    lines = ["# Эталон бичвэр (WER-ийн тулд)", "",
             "Сегмент бүрийн аудиог сонсоод, ЯГ хэлснээр нь доорх файлд бичнэ.",
             "Whisper-ийн бичсэнийг харж засах биш, шинээр сонсож бичнэ (тэгэхгүй бол WER дорддог).",
             "Цэг, том жижиг үсэг хамаагүй. Аан, өө зэрэг чөдөр авиаг ч бичнэ.", ""]
    total = 0
    for spk, sids in sorted(by_spk.items()):
        for sid in rnd.sample(sids, min(n, len(sids))):
            f = out_dir / f"{sid}.txt"
            if not f.exists():
                f.write_text("", encoding="utf-8")
            wav = next((j.get("wav_path") for j in [main_run[sid]] if j.get("wav_path")), "")
            lines.append(f"- [ ] `{f.name}`  ← {wav or 'data/segments/' + sid + '.wav'}")
            total += 1
    (out_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{total} сегментийн хоосон файл бэлэн: {out_dir}/")
    print(f"Сонсоод бичсэний дараа: python asr_quality.py --reference {out_dir}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_root_arg(p)
    p.add_argument("--tag", default="medium", help="хоёр дахь моделийн туршилтын нэр (asr.py --tag)")
    p.add_argument("--reference", help="хүний бичсэн эталон бичвэрийн хавтас: <segment_id>.txt")
    p.add_argument("--unit", choices=["char", "word"], default="char", help="CER (char) эсвэл WER (word)")
    p.add_argument("--pick", type=int, metavar="N",
                   help="test хүн тус бүрээс N сегмент сонгож, эталон бичих хоосон файл бэлдэнэ")
    args = p.parse_args()

    paths = Paths(args.root)
    main_run = load_run(paths, "main")
    if not main_run:
        sys.exit("[!] data/asr/ хоосон. Эхлээд asr.py ажиллуулна.")
    seg_split = {r["segment_id"]: (r.get("split", ""), r.get("speaker_id", ""))
                 for r in read_csv(paths.manifest / "segments.csv")} if \
        (paths.manifest / "segments.csv").exists() else {}

    if args.pick:
        pick_refs(paths, main_run, seg_split, args.pick, Path(args.reference or paths.root / "refs"))
        return

    res: dict = {"n_segments_main": len(main_run), "unit": args.unit}

    if args.reference:
        ref_dir = Path(args.reference)
        pairs = [(norm_text(f.read_text(encoding="utf-8")), text_of(main_run[f.stem]))
                 for f in sorted(ref_dir.glob("*.txt")) if f.stem in main_run]
        if not pairs:
            sys.exit(f"[!] {ref_dir}/ дотор тохирох <segment_id>.txt алга")
        scored = [rate(r, h, args.unit) for r, h in pairs]
        weighted = sum(v * n for v, n in scored) / sum(n for _, n in scored)
        res["human_reference"] = {"n": len(pairs), "mean": round(statistics.fmean(v for v, _ in scored), 4),
                                  "weighted": round(weighted, 4)}
        print(f"Эталонтой харьцуулсан {'CER' if args.unit == 'char' else 'WER'}: "
              f"{weighted:.1%} ({len(pairs)} сегмент)")
    else:
        other = load_run(paths, args.tag)
        common = sorted(set(main_run) & set(other))
        if not common:
            sys.exit(f"[!] main болон '{args.tag}' хоёрт нийтлэг сегмент алга")
        per_spk: dict[str, list] = {}
        scored = []
        for sid in common:
            a, b = text_of(main_run[sid]), text_of(other[sid])
            v, n = rate(a, b, args.unit)
            scored.append((v, n))
            per_spk.setdefault(seg_split.get(sid, ("", "?"))[1] or "?", []).append(v)
        weighted = sum(v * n for v, n in scored) / max(1, sum(n for _, n in scored))
        res["disagreement"] = {
            "tag": args.tag, "n": len(common),
            "weighted": round(weighted, 4),
            "mean": round(statistics.fmean(v for v, _ in scored), 4),
            "median": round(statistics.median(v for v, _ in scored), 4),
            "per_speaker": {k: round(statistics.fmean(v), 4) for k, v in sorted(per_spk.items())}}
        unit = "CER" if args.unit == "char" else "WER"
        print(f"Хоёр моделийн зөрүү ({unit}, large-v3 vs {args.tag}): {weighted:.1%} "
              f"({len(common)} нийтлэг сегмент)")
        print("Хүн тус бүр: " + ", ".join(f"{k} {v:.0%}" for k, v in res["disagreement"]["per_speaker"].items()))
        print("Энэ нь хоёр моделийн алдааны ДООД хязгаарыг л харуулна, WER биш.")

    probs, per_spk_prob = [], {}
    for sid, js in main_run.items():
        ws = [float(w.get("prob") or 0) for w in js.get("words", []) if w.get("prob") is not None]
        probs += ws
        if ws:
            per_spk_prob.setdefault(seg_split.get(sid, ("", "?"))[1] or "?", []).extend(ws)
    if probs:
        res["confidence"] = {"mean_word_prob": round(statistics.fmean(probs), 4),
                             "share_below_0.5": round(sum(x < 0.5 for x in probs) / len(probs), 4),
                             "per_speaker": {k: round(statistics.fmean(v), 4)
                                             for k, v in sorted(per_spk_prob.items())}}
        print(f"Whisper-ийн дундаж итгэл: {res['confidence']['mean_word_prob']:.3f}, "
              f"0.5-аас доош үг: {res['confidence']['share_below_0.5']:.1%}")

    out = paths.root / "reports"
    out.mkdir(parents=True, exist_ok=True)
    (out / "asr_quality.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print("-> reports/asr_quality.json")


if __name__ == "__main__":
    main()
