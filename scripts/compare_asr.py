"""Side-by-side text of two ASR runs on the same segments (made with asr.py --tag).

Usage:
    python compare_asr.py large-v3 mn-medium            # 10 random common segments
    python compare_asr.py large-v3 mn-medium --n 30 --out compare.txt

Read the two versions and judge which one a Mongolian reader understands better.
The numbers (fillers, timestamps) come from check_asr.py --tag <name>.
"""
from __future__ import annotations

import argparse
import json
import random

from common import Paths, add_root_arg


def load(paths: Paths, tag: str) -> dict[str, dict]:
    base = paths.asr / "_compare" / tag if tag != "main" else paths.asr
    out = {}
    for f in base.rglob("*.json"):
        if "_compare" in f.relative_to(base).parts or "_check" in f.relative_to(base).parts:
            continue
        js = json.loads(f.read_text(encoding="utf-8"))
        out[js["segment_id"]] = js
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_root_arg(p)
    p.add_argument("tag_a", help="эхний туршилт (main = үндсэн data/asr)")
    p.add_argument("tag_b")
    p.add_argument("--n", type=int, default=10)
    p.add_argument("--out", help="текст файлд хадгалах")
    args = p.parse_args()
    paths = Paths(args.root)
    a, b = load(paths, args.tag_a), load(paths, args.tag_b)
    common_ids = sorted(set(a) & set(b))
    if not common_ids:
        raise SystemExit("[!] Хоёр туршилтад давхцах сегмент алга. Хоёуланг нь ижил --sample-аар ажиллуулна уу.")
    ids = sorted(random.Random(0).sample(common_ids, min(args.n, len(common_ids))))
    lines = []
    for sid in ids:
        lines += [f"=== {sid}  ({a[sid]['duration_sec']:.1f} сек, wav: {a[sid]['speaker_id']}/{sid}.wav)",
                  f"[{args.tag_a}] {a[sid]['text']}", f"[{args.tag_b}] {b[sid]['text']}", ""]
    text = "\n".join(lines)
    print(text)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"-> {args.out}")


if __name__ == "__main__":
    main()
