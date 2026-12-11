"""Stage 6: cut the video with FFmpeg - audio and video together, never audio alone.

Method (robust for hundreds of cuts in an hour-long lecture):
  1. every KEPT stretch -> its own temporary MKV (H.264 + PCM), frame-accurate seek,
     25 ms fade-out + 25 ms fade-in at each join (50 ms transition, no clicks)
  2. concat demuxer -> one file; video stream copied, audio encoded to AAC ONCE.
Each frame is encoded once; PCM in the middle avoids AAC priming gaps that would
otherwise accumulate into audio/video drift.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path

FADE = 0.025


def probe(path: str | Path) -> dict:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                          "format=duration:stream=codec_type,avg_frame_rate",
                          "-of", "json", str(path)], capture_output=True, text=True, check=True).stdout
    js = json.loads(out)
    fps = 0.0
    for st in js.get("streams", []):
        if st["codec_type"] == "video" and st.get("avg_frame_rate", "0/0") != "0/0":
            num, den = st["avg_frame_rate"].split("/")
            fps = float(num) / float(den)
            break
    return {"duration": float(js["format"]["duration"]), "has_video": fps > 0, "fps": fps}


def keep_intervals(cuts: list[dict], total: float, min_keep: float = 0.05) -> list[tuple[float, float]]:
    keeps, cur = [], 0.0
    for c in sorted(cuts, key=lambda c: c["start"]):
        if c["start"] - cur >= min_keep:
            keeps.append((cur, c["start"]))
        cur = max(cur, c["end"])
    if total - cur >= min_keep:
        keeps.append((cur, total))
    return keeps


def render(src: str | Path, dst: str | Path, cuts: list[dict], crf: int = 20,
           preset: str = "veryfast", log=print) -> None:
    info = probe(src)
    keeps = keep_intervals(cuts, info["duration"])
    if info["fps"]:
        # snap to frame boundaries: audio and video parts then have identical lengths, so
        # the concat never pads and A/V stay in sync no matter how many cuts there are
        f = info["fps"]
        keeps = [(round(a * f) / f, round(b * f) / f) for a, b in keeps]
        keeps = [(a, b) for a, b in keeps if b - a >= 1 / f]
    tmp = Path(tempfile.mkdtemp(prefix="cleanvid_"))
    try:
        parts = []
        for i, (a, b) in enumerate(keeps):
            d = b - a
            fade = min(FADE, d / 4)
            af = f"afade=t=in:d={fade:.3f},afade=t=out:st={max(0.0, d - fade):.3f}:d={fade:.3f}"
            part = tmp / f"p{i:05d}.mkv"
            cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                   "-ss", f"{a:.3f}", "-to", f"{b:.3f}", "-i", str(src), "-af", af,
                   "-c:a", "pcm_s16le", "-ar", "48000"]
            cmd += (["-c:v", "libx264", "-preset", preset, "-crf", str(crf), "-pix_fmt", "yuv420p"]
                    if info["has_video"] else ["-vn"])
            subprocess.run(cmd + [str(part)], check=True)
            parts.append(part)
            if (i + 1) % 50 == 0 or i + 1 == len(keeps):
                log(f"  [edit] {i + 1}/{len(keeps)} хэсэг")
        lst = tmp / "list.txt"
        lst.write_text("".join(f"file '{p.as_posix()}'\n" for p in parts))
        cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "concat", "-safe", "0",
               "-i", str(lst)]
        cmd += ["-c:v", "copy"] if info["has_video"] else ["-vn"]
        cmd += ["-c:a", "aac", "-b:a", "192k"] if str(dst).lower().endswith((".mp4", ".m4a", ".mov")) \
            else ["-c:a", "pcm_s16le"]
        if str(dst).lower().endswith(".mp4"):
            cmd += ["-movflags", "+faststart"]
        subprocess.run(cmd + [str(dst)], check=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
