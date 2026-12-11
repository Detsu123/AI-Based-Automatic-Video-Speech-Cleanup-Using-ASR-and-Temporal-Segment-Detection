"""Helper: add every video/audio file in a folder to data/sources.csv as `path` rows.

Usage:
    python scan_local.py --root . "D:/lectures"          # absolute folder
    python scan_local.py --root . data/incoming           # folder relative to ROOT

Files already listed are skipped. New rows get an EMPTY speaker_id: open sources.csv
and fill speaker_id (SPK01...), gender, age_group, consent before running download.py.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from common import SOURCES_COLUMNS, Paths, add_root_arg, read_csv, write_csv

MEDIA = {".mp4", ".mkv", ".webm", ".mov", ".avi", ".m4a", ".mp3", ".wav", ".opus", ".ogg", ".flac", ".aac"}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_root_arg(p)
    p.add_argument("folder")
    args = p.parse_args()
    paths = Paths(args.root).ensure()
    folder = Path(args.folder).expanduser()
    if not folder.is_absolute():
        folder = paths.root / folder
    rows = read_csv(paths.sources_csv)
    known = {(paths.root / r["path"]).resolve() if not Path(r["path"]).is_absolute() else Path(r["path"]).resolve()
             for r in rows if r.get("path")}
    added = 0
    for f in sorted(folder.rglob("*")):
        if f.suffix.lower() in MEDIA and f.is_file() and f.resolve() not in known:
            try:
                rel = f.resolve().relative_to(paths.root.resolve()).as_posix()
            except ValueError:
                rel = str(f.resolve())
            rows.append({"speaker_id": "", "path": rel, "consent": "pending"})  # file name may hold a real name: not copied to notes
            added += 1
    write_csv(paths.sources_csv, rows, SOURCES_COLUMNS)
    print(f"{added} файл нэмлээ -> {paths.sources_csv}")
    if added:
        print("Одоо sources.csv-г нээж speaker_id, gender, age_group, consent-ийг бөглөнө үү.")


if __name__ == "__main__":
    main()
