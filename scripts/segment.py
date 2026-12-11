"""Step 2: cut each 16 kHz recording into 10-30 s chunks at silences (VAD).

Usage:
    python segment.py --root /content/drive/MyDrive/mn_speech_cleanup              # silero-vad (default)
    python segment.py --root ... --vad ffmpeg                                      # no torch needed
    python segment.py --root ... --min-sec 10 --max-sec 30 --force                 # redo everything

Pauses INSIDE a chunk are kept on purpose: long pauses and hesitations are exactly
what the cleanup model must learn to detect. We only choose WHERE to cut, at silences.
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

from common import (SAMPLE_RATE, SEGMENTS_COLUMNS, Paths, add_root_arg, fmt_h, read_csv,
                    write_csv)

Region = tuple[float, float]


# ---------------------------------------------------------------- speech detection
_silero = None


def vad_silero(wav: np.ndarray, sr: int) -> list[Region]:
    global _silero
    import torch
    from silero_vad import get_speech_timestamps, load_silero_vad
    if _silero is None:
        _silero = load_silero_vad()
    ts = get_speech_timestamps(torch.from_numpy(wav.astype(np.float32)), _silero,
                               sampling_rate=sr, threshold=0.5,
                               min_speech_duration_ms=250, min_silence_duration_ms=300,
                               speech_pad_ms=100, return_seconds=True)
    return [(float(t["start"]), float(t["end"])) for t in ts]


def vad_ffmpeg(path: Path, total: float, noise_db: float = -35, min_sil: float = 0.3) -> list[Region]:
    """Speech = complement of ffmpeg silencedetect. Cruder than silero (energy only)."""
    err = subprocess.run(
        ["ffmpeg", "-hide_banner", "-nostats", "-i", str(path), "-af",
         f"silencedetect=noise={noise_db}dB:d={min_sil}", "-f", "null", "-"],
        capture_output=True, text=True).stderr
    starts = [float(x) for x in re.findall(r"silence_start: (-?[\d.]+)", err)]
    ends = [float(x) for x in re.findall(r"silence_end: ([\d.]+)", err)]
    ends += [total] * (len(starts) - len(ends))  # file ended in silence
    regions, cur = [], 0.0
    for s, e in zip(starts, ends):
        if s > cur:
            regions.append((cur, s))
        cur = e
    if cur < total:
        regions.append((cur, total))
    return [(max(0.0, s), e) for s, e in regions if e - s >= 0.25]


# ---------------------------------------------------------------- chunking
def quietest_point(wav: np.ndarray, sr: int, lo: float, hi: float, frame: float = 0.05) -> float:
    """Time of the lowest-energy 50 ms frame in [lo, hi] - used to split over-long speech."""
    a, b = int(lo * sr), int(hi * sr)
    n = int(frame * sr)
    seg = wav[a:b]
    k = len(seg) // n
    if k < 1:
        return (lo + hi) / 2
    rms = np.sqrt((seg[:k * n].reshape(k, n).astype(np.float64) ** 2).mean(axis=1))
    return lo + (int(np.argmin(rms)) + 0.5) * frame


def build_chunks(regions: list[Region], wav: np.ndarray, sr: int, total: float,
                 min_sec: float, max_sec: float, max_gap: float, drop_below: float,
                 pad: float = 0.25) -> list[Region]:
    """Greedy: grow a chunk region by region; cut at the middle of a silence once the
    chunk is >= min_sec, or before it would exceed max_sec. A silence longer than
    max_gap (break, music, slide change) always ends the chunk."""
    if not regions:
        return []
    chunks: list[Region] = []
    c_start, c_end = regions[0]
    prev_end = 0.0  # end of previous chunk, so chunks never overlap

    def close(next_start: float | None):
        nonlocal prev_end
        left = max(prev_end, c_start - pad)
        right = c_end + pad if next_start is None else min(c_end + pad, (c_end + next_start) / 2)
        right = min(right, total)
        # speech that alone is longer than max_sec: split at quietest points
        pieces, s = [], left
        while right - s > max_sec:
            hi = min(s + max_sec, right - min_sec)  # leave >= min_sec for the remainder
            if hi <= s + min_sec:
                hi = s + max_sec
            cut = quietest_point(wav, sr, s + min_sec, hi)
            pieces.append((s, cut))
            s = cut
        pieces.append((s, right))
        chunks.extend(pieces)
        prev_end = right

    for s, e in regions[1:]:
        gap = s - c_end
        cur_len = c_end - c_start
        if gap > max_gap or (cur_len >= min_sec) or (e - c_start > max_sec and cur_len >= drop_below):
            close(s)
            c_start, c_end = s, e
        else:
            c_end = e
    close(None)
    return [(round(a, 3), round(b, 3)) for a, b in chunks if b - a >= drop_below]


# ---------------------------------------------------------------- main
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_root_arg(p)
    p.add_argument("--vad", choices=["silero", "ffmpeg"], default="silero")
    p.add_argument("--min-sec", type=float, default=10.0)
    p.add_argument("--max-sec", type=float, default=30.0)
    p.add_argument("--max-gap", type=float, default=4.0,
                   help="үүнээс урт чимээгүй хэсэг сегментийг заавал таслана (сек)")
    p.add_argument("--drop-below", type=float, default=3.0,
                   help="үүнээс богино үлдэгдэл сегментийг хаяна (сек)")
    p.add_argument("--only", help="зөвхөн энэ recording_id эсвэл speaker_id")
    p.add_argument("--force", action="store_true", help="өмнө хуваасныг дахин хуваах")
    args = p.parse_args()
    if not 0 < args.min_sec < args.max_sec:
        sys.exit("--min-sec < --max-sec байх ёстой")

    paths = Paths(args.root).ensure()
    recordings = read_csv(paths.recordings_csv)
    if not recordings:
        sys.exit(f"[!] {paths.recordings_csv} хоосон. Эхлээд download.py ажиллуулна уу.")
    segments = read_csv(paths.segments_csv)
    done = {s["recording_id"] for s in segments}

    for rec in recordings:
        rid, spk = rec["recording_id"], rec["speaker_id"]
        if args.only and args.only not in (rid, spk):
            continue
        if rid in done and not args.force:
            print(f"[have] {rid}")
            continue
        wav_path = paths.abs(rec["wav_path"])
        wav, sr = sf.read(wav_path, dtype="float32")
        if sr != SAMPLE_RATE or wav.ndim != 1:
            sys.exit(f"[!] {wav_path}: {SAMPLE_RATE} Hz mono биш байна")
        total = len(wav) / sr

        regions = vad_silero(wav, sr) if args.vad == "silero" else vad_ffmpeg(wav_path, total)
        chunks = build_chunks(regions, wav, sr, total, args.min_sec, args.max_sec,
                              args.max_gap, args.drop_below)

        out_dir = paths.segments / spk
        out_dir.mkdir(parents=True, exist_ok=True)
        for old in out_dir.glob(f"{rid}_*.wav"):  # clean previous run of this recording
            old.unlink()
        segments = [s for s in segments if s["recording_id"] != rid]

        for i, (a, b) in enumerate(chunks, start=1):
            seg_id = f"{rid}_{i:04d}"
            out = out_dir / f"{seg_id}.wav"
            sf.write(out, wav[int(a * sr):int(b * sr)], sr, subtype="PCM_16")
            speech = sum(max(0.0, min(e, b) - max(s, a)) for s, e in regions)
            segments.append({
                "segment_id": seg_id, "recording_id": rid, "speaker_id": spk,
                "split": rec.get("split", ""), "start_sec": f"{a:.3f}", "end_sec": f"{b:.3f}",
                "duration_sec": f"{b - a:.3f}", "speech_sec": f"{speech:.3f}",
                "wav_path": paths.rel(out), "vad": args.vad, "asr_path": "",
                "label_status": "todo",
            })
        segments.sort(key=lambda s: s["segment_id"])
        write_csv(paths.segments_csv, segments, SEGMENTS_COLUMNS)

        kept = sum(b - a for a, b in chunks)
        speech_total = sum(e - s for s, e in regions)
        lens = [b - a for a, b in chunks]
        print(f"[seg ] {rid}: {len(chunks)} сегмент, {fmt_h(kept)} / {fmt_h(total)} хадгалсан "
              f"(яриа {fmt_h(speech_total)}), урт {min(lens, default=0):.1f}-{max(lens, default=0):.1f} сек")


if __name__ == "__main__":
    main()
