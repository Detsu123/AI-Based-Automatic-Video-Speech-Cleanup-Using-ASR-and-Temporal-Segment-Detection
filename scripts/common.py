"""Shared paths and CSV helpers for the Mongolian speech-cleanup dataset pipeline.

Every script takes --root (or env MNSC_ROOT). Folder layout under ROOT:

    data/sources.csv          # INPUT: one row per video you want (you fill this in)
    data/raw/                 # original audio from YouTube (m4a/webm/opus)
    data/wav16k/              # full recordings, 16 kHz mono 16-bit WAV
    data/segments/SPKxx/      # 10-30 s VAD chunks
    data/asr/                 # Whisper JSON output (next stage)
    data/labeled/             # annotated CSV (later stage)
    data/manifest/            # recordings.csv, segments.csv, metadata.json
    data/splits/              # train/val/test speaker lists (frozen once written)
    data/_private/            # real names, titles, consent forms. NEVER share/publish.
"""
from __future__ import annotations

import argparse
import csv
import os
import re
import subprocess
from pathlib import Path

DEFAULT_ROOT = os.environ.get("MNSC_ROOT", "./mn_speech_cleanup")
SAMPLE_RATE = 16000
SPEAKER_RE = re.compile(r"^SPK\d{2}$")

SUBDIRS = ["raw", "wav16k", "segments", "asr", "labeled", "manifest", "splits", "_private"]

SOURCES_COLUMNS = [
    "speaker_id", "url", "path", "gender", "age_group", "consent", "license",
    "trim_start", "trim_end", "split", "notes",
]
RECORDINGS_COLUMNS = [
    "recording_id", "speaker_id", "source_url", "gender", "age_group", "consent",
    "license", "trim_start", "trim_end", "orig_duration_sec", "duration_sec",
    "raw_path", "wav_path", "split", "downloaded_at", "notes",
]
SEGMENTS_COLUMNS = [
    "segment_id", "recording_id", "speaker_id", "split", "start_sec", "end_sec",
    "duration_sec", "speech_sec", "wav_path", "vad", "asr_path", "label_status",
]
PRIVATE_COLUMNS = ["recording_id", "speaker_id", "source_url", "source_path", "title", "channel", "upload_date"]


def add_root_arg(p: argparse.ArgumentParser) -> None:
    p.add_argument("--root", default=DEFAULT_ROOT,
                   help="dataset root (default: $MNSC_ROOT or ./mn_speech_cleanup)")


class Paths:
    def __init__(self, root: str | Path):
        self.root = Path(root).expanduser()
        self.data = self.root / "data"
        for name in SUBDIRS:
            setattr(self, name.lstrip("_"), self.data / name)
        self.sources_csv = self.data / "sources.csv"
        self.recordings_csv = self.manifest / "recordings.csv"
        self.segments_csv = self.manifest / "segments.csv"
        self.metadata_json = self.manifest / "metadata.json"
        self.private_csv = self.private / "sources_private.csv"

    def ensure(self) -> "Paths":
        for name in SUBDIRS:
            (self.data / name).mkdir(parents=True, exist_ok=True)
        return self

    def rel(self, p: Path) -> str:
        """Paths stored in manifests are relative to ROOT so the dataset can move."""
        return Path(p).relative_to(self.root).as_posix()

    def abs(self, rel: str) -> Path:
        return self.root / rel


def read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8-sig") as f:
        return [{k.strip(): (v or "").strip() for k, v in row.items() if k} for row in csv.DictReader(f)]


def write_csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in columns})
    os.replace(tmp, path)  # atomic: a crash never leaves a half-written manifest


def upsert(rows: list[dict], new: dict, key: str) -> list[dict]:
    out = [r for r in rows if r.get(key) != new[key]]
    out.append(new)
    return sorted(out, key=lambda r: r[key])


def parse_time(s: str) -> float | None:
    """'', '90', '1:30', '01:02:03.5' -> seconds (None if empty)."""
    s = (s or "").strip()
    if not s:
        return None
    sec = 0.0
    for part in s.split(":"):
        sec = sec * 60 + float(part)
    return sec


def ffprobe_duration(path: Path) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=nw=1:nk=1", str(path)],
        capture_output=True, text=True, check=True).stdout.strip()
    return float(out)


def fmt_h(sec: float) -> str:
    sec = int(round(sec))
    return f"{sec // 3600}:{sec % 3600 // 60:02d}:{sec % 60:02d}"
