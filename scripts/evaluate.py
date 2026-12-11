"""Stage 7: classification metrics against your annotation (the thesis' headline numbers).

Finished tables go to data/labeled/done/SPKxx.csv (copy them there from todo/ when a speaker
is completely annotated). Only those are evaluated.

Usage:
    python evaluate.py                               # rule baseline on the TEST speakers
    python evaluate.py --split val --sweep           # + precision/recall at every threshold
    python evaluate.py --pred-dir data/predictions/xlmr --threshold 0.6   # the neural model

Reported (never accuracy - an all-KEEP model already scores ~90%):
  remove-vs-keep  Precision / Recall / F1  (what the editor actually uses)
  per class       P / R / F1 for KEEP, FILLER, REPEAT, FALSE_START, DISCOURSE + macro-F1
  confusion matrix, per-speaker F1, threshold sweep (with --sweep)
Output: reports/eval_<system>_<split>.json and .md
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from baseline import score
from common import Paths, add_root_arg, read_csv
from features import table_runs

CLASSES = ["KEEP", "FILLER", "REPEAT", "FALSE_START", "DISCOURSE"]
REMOVAL = CLASSES[1:]
REASON_TO_CLASS = {"FILLER": "FILLER", "GAP": "FILLER", "REPEAT": "REPEAT", "DISCOURSE": "DISCOURSE",
                   "KEEP": "KEEP"}


def load_gold(paths: Paths, split: str | None) -> dict[str, list[dict]]:
    done = paths.labeled / "done"
    files = sorted(done.glob("SPK*.csv"))
    if not files:
        sys.exit(f"[!] {paths.rel(done)}/ хоосон. Бүрэн тэмдэглэсэн SPKxx.csv-г todo/-оос тийш хуулна уу.")
    out, bad = {}, []
    for f in files:
        rows = read_csv(f)
        if split and rows and rows[0].get("split") != split:
            continue
        for r in rows:
            r["label"] = (r.get("label") or "KEEP").strip().upper()
            if r["label"] not in CLASSES:
                bad.append(f"{f.name} idx={r.get('idx')}: '{r['label']}'")
        out[f.stem] = rows
    if bad:
        sys.exit("[!] Үл мэдэгдэх label:\n  " + "\n  ".join(bad[:20]))
    if not out:
        sys.exit(f"[!] done/ дотор split={split} хүн алга.")
    return out


def baseline_preds(rows: list[dict]) -> list[tuple[float, str]]:
    """Re-derive features from the table itself, exactly as clean_video.py would."""
    preds = []
    for toks, _ in table_runs(rows):
        score(toks)
        preds += [(t["p_remove"], REASON_TO_CLASS[t["reason"]]) for t in toks]
    return preds


def file_preds(pred_dir: Path, spk: str, rows: list[dict]) -> list[tuple[float, str]]:
    f = pred_dir / f"{spk}.csv"
    if not f.exists():
        sys.exit(f"[!] таамаглал алга: {f}")
    by_idx = {p["idx"]: p for p in read_csv(f)}
    missing = [r["idx"] for r in rows if r["idx"] not in by_idx]
    if missing:
        sys.exit(f"[!] {f.name}: {len(missing)} мөрийн таамаглал дутуу (жишээ idx {missing[:5]})")
    return [(float(by_idx[r["idx"]]["p_remove"]), by_idx[r["idx"]]["pred_label"]) for r in rows]


def prf(tp: int, fp: int, fn: int) -> dict:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4), "support": tp + fn}


def metrics(gold: list[str], probs: list[float], plabels: list[str], thr: float) -> dict:
    pred = [pl if p >= thr and pl != "KEEP" else "KEEP" for p, pl in zip(probs, plabels)]
    g_rm = [g != "KEEP" for g in gold]
    p_rm = [p != "KEEP" for p in pred]
    binary = prf(sum(a and b for a, b in zip(g_rm, p_rm)), sum(b and not a for a, b in zip(g_rm, p_rm)),
                 sum(a and not b for a, b in zip(g_rm, p_rm)))
    per = {c: prf(sum(g == c and p == c for g, p in zip(gold, pred)),
                  sum(g != c and p == c for g, p in zip(gold, pred)),
                  sum(g == c and p != c for g, p in zip(gold, pred))) for c in CLASSES}
    present = [c for c in REMOVAL if per[c]["support"]]
    macro = round(sum(per[c]["f1"] for c in present) / len(present), 4) if present else 0.0
    conf = {g: {p: 0 for p in CLASSES} for g in CLASSES}
    for g, p in zip(gold, pred):
        conf[g][p] += 1
    return {"threshold": thr, "remove_vs_keep": binary, "per_class": per, "macro_f1_removal": macro,
            "confusion": conf, "n_tokens": len(gold), "gold_counts": dict(Counter(gold))}


def to_md(res: dict) -> str:
    b = res["remove_vs_keep"]
    lines = [f"# Үнэлгээ: {res['system']} · split={res['split']} · threshold={res['threshold']}", "",
             f"Токен: {res['n_tokens']} (хүн: {', '.join(res['speakers'])})", "",
             "| | Precision | Recall | F1 | Support |", "|---|---|---|---|---|",
             f"| **Хасах vs үлдээх** | {b['precision']:.3f} | {b['recall']:.3f} | {b['f1']:.3f} | {b['support']} |"]
    for c in CLASSES:
        m = res["per_class"][c]
        lines.append(f"| {c} | {m['precision']:.3f} | {m['recall']:.3f} | {m['f1']:.3f} | {m['support']} |")
    lines += [f"| macro-F1 (хасах ангиллууд) | | | {res['macro_f1_removal']:.3f} | |", "",
              "## Confusion (мөр = жинхэнэ, багана = таамаг)", "",
              "| | " + " | ".join(CLASSES) + " |", "|---" * (len(CLASSES) + 1) + "|"]
    for g in CLASSES:
        lines.append(f"| {g} | " + " | ".join(str(res["confusion"][g][p]) for p in CLASSES) + " |")
    lines += ["", "## Хүн тус бүр (хасах vs үлдээх)", "", "| speaker | P | R | F1 | support |", "|---|---|---|---|---|"]
    for s, m in res["per_speaker"].items():
        lines.append(f"| {s} | {m['precision']:.3f} | {m['recall']:.3f} | {m['f1']:.3f} | {m['support']} |")
    if res.get("sweep"):
        lines += ["", "## Threshold sweep", "", "| threshold | P | R | F1 |", "|---|---|---|---|"]
        for s in res["sweep"]:
            lines.append(f"| {s['threshold']:.2f} | {s['precision']:.3f} | {s['recall']:.3f} | {s['f1']:.3f} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_root_arg(p)
    p.add_argument("--split", default="test", help="test / val / train / all")
    p.add_argument("--pred-dir", help="загварын таамаглал (SPKxx.csv: idx,p_remove,pred_label)")
    p.add_argument("--threshold", type=float, default=None,
                   help="анхдагч: <pred-dir>/meta.json-ийн threshold (val дээр тааруулсан), үгүй бол 0.75")
    p.add_argument("--sweep", action="store_true", help="threshold бүрийн P/R/F1")
    args = p.parse_args()

    paths = Paths(args.root)
    gold_by_spk = load_gold(paths, None if args.split == "all" else args.split)
    system = Path(args.pred_dir).name if args.pred_dir else "baseline"
    pred_dir = Path(args.pred_dir) if args.pred_dir else None
    if pred_dir and not pred_dir.is_absolute():
        pred_dir = paths.root / pred_dir

    if args.threshold is None:
        meta = pred_dir / "meta.json" if pred_dir else None
        args.threshold = json.loads(meta.read_text())["threshold"] if meta and meta.exists() else 0.75

    gold, probs, plabels, per_spk = [], [], [], {}
    for spk, rows in sorted(gold_by_spk.items()):
        preds = file_preds(pred_dir, spk, rows) if pred_dir else baseline_preds(rows)
        g = [r["label"] for r in rows]
        gold += g
        probs += [x[0] for x in preds]
        plabels += [x[1] for x in preds]
        per_spk[spk] = metrics(g, [x[0] for x in preds], [x[1] for x in preds], args.threshold)["remove_vs_keep"]

    res = metrics(gold, probs, plabels, args.threshold)
    res.update({"system": system, "split": args.split, "speakers": sorted(gold_by_spk), "per_speaker": per_spk})
    if args.sweep:
        res["sweep"] = [{"threshold": t, **metrics(gold, probs, plabels, t)["remove_vs_keep"]}
                        for t in [round(0.05 * k, 2) for k in range(1, 20)]]
    out_dir = paths.root / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"eval_{system}_{args.split}"
    (out_dir / f"{stem}.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    md = to_md(res)
    (out_dir / f"{stem}.md").write_text(md, encoding="utf-8")
    print(md)
    print(f"-> reports/{stem}.md, .json")


if __name__ == "__main__":
    main()
