"""Stage 4b (optional): text-only pre-labelling, to speed the human annotation up.

Writes TWO new columns next to your own and never touches `label`:
    llm_label  - the suggested class (KEEP / FILLER / REPEAT / DISCOURSE)
    llm_why    - the rule that fired, so the suggestion can be argued with
    listen     - 1 = this row cannot be decided from text, listen to it

It reads only Whisper's text and the timings, never the audio, so it cannot hear
whether a <GAP> is "аан" or a breath, nor whether "за" was said as a hesitation.
Those rows get listen=1 and stay KEEP. The human decision stays the ground truth;
this only moves the obvious cases out of the way.

Usage:
    python prelabel.py                                 # data/labeled/todo/*.csv -> todo/prelabeled/
    python prelabel.py --in-dir some/dir --out-dir other/dir
    python prelabel.py --apply       # also copy llm_label into the empty `label` column
"""
from __future__ import annotations

import argparse
import csv
import re
from collections import Counter
from pathlib import Path

GAP = "<GAP>"
# hesitation sounds: аан / аа / ааа / өө / ээ / ээм / ммм / хм, with any trailing punctuation
FILLER_RE = re.compile(r"^(а{2,}н?|ө{2,}м?|э{2,}м?|ы{2,}|м{2,}|хм+|аан|ээм|ээг)$")
# only these three may be cut as discourse markers, and only mid-sentence (see the guideline)
CUTTABLE = {"за", "заа", "тэгээд", "нөгөө"}
SENT_END = re.compile(r"[.!?…]$")
COLS_EXTRA = ["llm_label", "llm_why", "listen"]


def norm(w: str) -> str:
    return re.sub(r"[^\w<>]+", "", (w or "").strip().lower())


def prelabel(rows: list[dict]) -> None:
    n = len(rows)
    for i, r in enumerate(rows):
        word = (r.get("word") or "").strip()
        prev = rows[i - 1] if i and rows[i - 1]["video_id"] == r["video_id"] else None
        nxt = rows[i + 1] if i + 1 < n and rows[i + 1]["video_id"] == r["video_id"] else None
        t, p, x = norm(word), norm(prev["word"]) if prev else "", norm(nxt["word"]) if nxt else ""
        label, why, listen = "KEEP", "", 0

        if word == GAP:
            why, listen = "Whisper үг бичээгүй, VAD яриа сонссон: аан/өө мөн эсэхийг сонсоно", 1
        elif FILLER_RE.match(t):
            label, why = "FILLER", "чөдөр авиа"
        elif t and t == x:
            label, why = "REPEAT", "дараагийн үгтэй ижил (сүүлийнхийг үлдээнэ)"
        elif t in CUTTABLE:
            new_sentence = prev is None or bool(SENT_END.search((prev["word"] or "").strip()))
            if new_sentence:
                why, listen = f"'{word}' өгүүлбэрийн эхэнд: шинэ санаа эхлүүлсэн бол KEEP", 1
            else:
                label, why = "DISCOURSE", f"'{word}' өгүүлбэрийн дунд, утга нэмэхгүй"
                listen = 1
        r["llm_label"], r["llm_why"], r["listen"] = label, why, listen


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--in-dir", default="dataset/data/labeled/todo")
    p.add_argument("--out-dir", default="dataset/data/labeled/todo/prelabeled")
    p.add_argument("--apply", action="store_true", help="llm_label-ийг хоосон label баганад хуулна")
    args = p.parse_args()

    in_dir, out_dir = Path(args.in_dir), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(f for f in in_dir.glob("*.csv") if f.parent == in_dir)
    if not files:
        raise SystemExit(f"[!] {in_dir}/ дотор CSV алга")

    grand = Counter()
    for f in files:
        rows = list(csv.DictReader(open(f, encoding="utf-8-sig")))
        if not rows:
            continue
        prelabel(rows)
        if args.apply:
            for r in rows:
                if not (r.get("label") or "").strip() or r["label"] == "KEEP":
                    r["label"] = r["llm_label"]
        cols = [c for c in rows[0] if c not in COLS_EXTRA] + COLS_EXTRA
        with open(out_dir / f.name, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)
        c = Counter(r["llm_label"] for r in rows)
        listen = sum(int(r["listen"]) for r in rows)
        grand.update(c)
        grand["listen"] += listen
        grand["rows"] += len(rows)
        print(f"{f.stem}: {len(rows)} мөр | FILLER {c['FILLER']} REPEAT {c['REPEAT']} "
              f"DISCOURSE {c['DISCOURSE']} | сонсох {listen} ({listen / len(rows):.0%})")
    print(f"\nНийт {grand['rows']} мөр: FILLER {grand['FILLER']}, REPEAT {grand['REPEAT']}, "
          f"DISCOURSE {grand['DISCOURSE']}, сонсох шаардлагатай {grand['listen']}")
    print(f"-> {out_dir}/")


if __name__ == "__main__":
    main()
