"""Step 3: speaker-disjoint train/val/test split (default 70/15/15 by HOURS).

A speaker appears in exactly one split. With ~10 speakers the ratio cannot be exact,
so we search every assignment and pick the one closest to the target hours while
keeping both genders in train and (if test has >=2 speakers) in test.

Usage:
    python split.py --root ...            # compute + write data/splits/ (refuses to overwrite)
    python split.py --root ... --dry-run  # show the proposal only
    python split.py --root ... --force    # overwrite a frozen split (avoid after training starts!)

Manual override: put train/val/test in the `split` column of sources.csv for a speaker
and that speaker stays fixed; the others are searched around it.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from collections import defaultdict

from common import (RECORDINGS_COLUMNS, SEGMENTS_COLUMNS, Paths, add_root_arg, fmt_h, read_csv,
                    write_csv)

SPLITS = ("train", "val", "test")


def speaker_table(paths: Paths) -> dict[str, dict]:
    recs = read_csv(paths.recordings_csv)
    segs = read_csv(paths.segments_csv)
    srcs = read_csv(paths.sources_csv)
    if not recs:
        sys.exit("[!] recordings.csv хоосон.")
    spk = defaultdict(lambda: {"sec": 0.0, "gender": "", "fixed": ""})
    # prefer segmented duration (what is actually used); fall back to full recording
    if segs:
        for s in segs:
            spk[s["speaker_id"]]["sec"] += float(s["duration_sec"])
    else:
        for r in recs:
            spk[r["speaker_id"]]["sec"] += float(r["duration_sec"] or 0)
    for r in recs + srcs:
        if r.get("speaker_id") in spk:
            spk[r["speaker_id"]]["gender"] = spk[r["speaker_id"]]["gender"] or r.get("gender", "").upper()
    for r in srcs:
        if r.get("split") in SPLITS and r["speaker_id"] in spk:
            spk[r["speaker_id"]]["fixed"] = r["split"]
    return dict(spk)


def cost(assign: dict[str, str], spk: dict, ratios: dict[str, float]) -> float:
    total = sum(v["sec"] for v in spk.values())
    hours = {s: 0.0 for s in SPLITS}
    members = {s: [] for s in SPLITS}
    for k, s in assign.items():
        hours[s] += spk[k]["sec"]
        members[s].append(k)
    if any(not members[s] for s in SPLITS):
        return float("inf")
    c = sum((hours[s] / total - ratios[s]) ** 2 for s in SPLITS)
    if len(members["val"]) > len(members["test"]):
        c += 0.003  # with few speakers, more test speakers make the final numbers more reliable
    genders = {v["gender"] for v in spk.values() if v["gender"] in ("M", "F")}
    if len(genders) == 2:
        for s in ("train", "test"):
            g = {spk[k]["gender"] for k in members[s]}
            if (s == "train" or len(members[s]) >= 2) and not genders <= g:
                c += 0.05  # strong but not absolute preference
    return c


def search(spk: dict, ratios: dict[str, float]) -> dict[str, str]:
    free = sorted(k for k, v in spk.items() if not v["fixed"])
    fixed = {k: v["fixed"] for k, v in spk.items() if v["fixed"]}
    if len(free) > 13:
        sys.exit("[!] 13-аас олон чөлөөт хүн байна; зарим хүнийг sources.csv-ийн split баганаар тогтооно уу.")
    best, best_c = None, float("inf")
    for combo in itertools.product(SPLITS, repeat=len(free)):  # deterministic order
        a = dict(fixed, **dict(zip(free, combo)))
        c = cost(a, spk, ratios)
        if c < best_c - 1e-12:
            best, best_c = a, c
    if best is None:
        sys.exit("[!] train/val/test бүрт дор хаяж 1 хүн оногдох боломжгүй (3-аас цөөн хүн?).")
    return best


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_root_arg(p)
    p.add_argument("--ratios", default="0.70,0.15,0.15", help="train,val,test")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--force", action="store_true")
    args = p.parse_args()

    paths = Paths(args.root).ensure()
    split_json = paths.splits / "split.json"
    if split_json.exists() and not args.force and not args.dry_run:
        sys.exit(f"[!] {split_json} аль хэдийн байна (хуваалт царцсан). "
                 "Шинэ хүн нэмсэн бол sources.csv-д split-ийг гараар бичих эсвэл --force.")

    ratios = dict(zip(SPLITS, map(float, args.ratios.split(","))))
    spk = speaker_table(paths)
    assign = search(spk, ratios)

    total = sum(v["sec"] for v in spk.values())
    print(f"{'split':6} {'хүн':>4} {'хугацаа':>9} {'хувь':>6}  speakers")
    summary = {}
    for s in SPLITS:
        ks = sorted(k for k in assign if assign[k] == s)
        sec = sum(spk[k]["sec"] for k in ks)
        summary[s] = {"speakers": ks, "hours": round(sec / 3600, 3),
                      "share": round(sec / total, 3) if total else 0}
        tag = ", ".join(f"{k}({spk[k]['gender'] or '?'}{'*' if spk[k]['fixed'] else ''})" for k in ks)
        print(f"{s:6} {len(ks):>4} {fmt_h(sec):>9} {sec / total:>6.1%}  {tag}")
    print("(* = sources.csv-д гараар тогтоосон)")
    if args.dry_run:
        return

    for s in SPLITS:
        (paths.splits / f"{s}_speakers.txt").write_text("\n".join(summary[s]["speakers"]) + "\n")
    split_json.write_text(json.dumps({"ratios_target": ratios, "splits": summary,
                                      "unit": "speaker (speaker-disjoint)"}, indent=2, ensure_ascii=False))
    # propagate into the manifests
    for csv_path, cols in ((paths.recordings_csv, RECORDINGS_COLUMNS), (paths.segments_csv, SEGMENTS_COLUMNS)):
        rows = read_csv(csv_path)
        for r in rows:
            r["split"] = assign.get(r["speaker_id"], "")
        if rows:
            write_csv(csv_path, rows, cols)
    print(f"\n-> {paths.rel(paths.splits)}/ болон manifest-ийн split багана шинэчлэгдлээ.")


if __name__ == "__main__":
    main()
