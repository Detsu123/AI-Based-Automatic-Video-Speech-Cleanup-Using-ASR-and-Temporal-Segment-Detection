"""Step 1: download YouTube audio listed in data/sources.csv and convert to 16 kHz mono WAV.

Each row needs EITHER a `url` (downloaded with yt-dlp) OR a `path` to a video/audio file you
already have on disk (mp4, mkv, webm, m4a, mp3, wav ...). For local files, keep the original
YouTube link in `url` too if you know it - it is stored as provenance only and NOT downloaded.
`path` may be absolute or relative to --root. Local files are never moved or deleted.

Usage:
    python download.py --root /content/drive/MyDrive/mn_speech_cleanup --probe   # durations only, no download
    python download.py --root /content/drive/MyDrive/mn_speech_cleanup           # download + convert
    python download.py --root ... --only SPK03 --cookies cookies.txt

Safe to re-run: recordings whose WAV already exists are skipped.
Recording ids (SPK01_R01, SPK01_R02, ...) are tied to the URL and never change,
even if you reorder or delete rows in sources.csv.
"""
from __future__ import annotations

import argparse
import datetime as dt
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

from common import (PRIVATE_COLUMNS, RECORDINGS_COLUMNS, SAMPLE_RATE, SPEAKER_RE, Paths,
                    add_root_arg, ffprobe_duration, fmt_h, parse_time, read_csv, upsert,
                    write_csv)

TARGET_HOURS = 8.0


def load_sources(paths: Paths) -> list[dict]:
    rows = read_csv(paths.sources_csv)
    if not rows:
        sys.exit(f"[!] {paths.sources_csv} хоосон эсвэл байхгүй байна. Эхлээд бөглөнө үү.")
    bad, seen = [], set()
    for i, r in enumerate(rows, start=2):  # line 1 is the header
        r.setdefault("path", "")
        if not SPEAKER_RE.match(r.get("speaker_id", "")):
            bad.append(f"мөр {i}: speaker_id '{r.get('speaker_id')}' нь SPK01 хэлбэртэй байх ёстой")
        if r["path"]:
            if not local_file(paths, r["path"]).is_file():
                bad.append(f"мөр {i}: файл олдсонгүй: {local_file(paths, r['path'])}")
        elif not r.get("url", "").startswith("http"):
            bad.append(f"мөр {i}: url эсвэл path-ийн аль нэгийг бөглөнө үү")
        elif "list=" in r["url"] and "watch?v=" not in r["url"]:
            bad.append(f"мөр {i}: playlist URL байна; бичлэг тус бүрийн URL-ийг тусад нь оруулна уу")
        if key(r) in seen:
            bad.append(f"мөр {i}: давхардсан url/path")
        seen.add(key(r))
    if bad:
        sys.exit("[!] sources.csv алдаатай:\n  " + "\n  ".join(bad))
    return rows


def key(r: dict) -> str:
    """Identity of a source row: the local file if given, else the URL."""
    return r.get("path") or r.get("url", "")


def local_file(paths: Paths, p: str) -> Path:
    f = Path(p.strip('"')).expanduser()
    return f if f.is_absolute() else paths.root / f


def assign_ids(rows: list[dict], private: list[dict]) -> dict[str, str]:
    """url -> recording_id; reuse ids already issued, never renumber."""
    by_url = {p["source_url"]: p["recording_id"] for p in private}
    used = defaultdict(set)
    for rid in by_url.values():
        spk, n = rid.split("_R")
        used[spk].add(int(n))
    for r in rows:
        if key(r) in by_url:
            continue
        n = 1
        while n in used[r["speaker_id"]]:
            n += 1
        used[r["speaker_id"]].add(n)
        by_url[key(r)] = f"{r['speaker_id']}_R{n:02d}"
    return by_url


def ydl_opts(args, outtmpl: str | None = None) -> dict:
    o = {"format": "bestaudio/best", "noplaylist": True, "quiet": True,
         "no_warnings": True, "noprogress": True, "retries": 5, "fragment_retries": 5}
    if outtmpl:
        o["outtmpl"] = outtmpl
    if args.cookies:
        o["cookiefile"] = args.cookies
    return o


def to_wav(src, dst, trim_start: float | None, trim_end: float | None) -> None:
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"]
    if trim_start:
        cmd += ["-ss", f"{trim_start:.3f}"]
    if trim_end:
        cmd += ["-to", f"{trim_end:.3f}"]
    # -ss/-to before -i = fast input seek; -to is then measured on the original timeline
    cmd += ["-i", str(src), "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE),
            "-sample_fmt", "s16", "-c:a", "pcm_s16le", str(dst)]
    subprocess.run(cmd, check=True)


def explain(err: Exception) -> str:
    msg = str(err)
    if "Sign in to confirm" in msg or "bot" in msg.lower():
        return (msg + "\n    -> YouTube энэ IP-г бот гэж хаасан (Colab дээр түгээмэл). "
                "Браузераасаа cookies.txt экспортлоод --cookies cookies.txt гэж өгнө үү, "
                "эсвэл локал компьютер дээрээ ажиллуулна уу.")
    return msg


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_root_arg(p)
    p.add_argument("--probe", action="store_true", help="зөвхөн хугацааг шалгах, татахгүй")
    p.add_argument("--only", help="зөвхөн энэ speaker_id (жишээ: SPK03)")
    p.add_argument("--cookies", help="YouTube cookies.txt (бот шалгалтад)")
    p.add_argument("--keep-raw", action="store_true", default=True,
                   help="эх аудиог raw/-д хадгалах (default)")
    p.add_argument("--no-keep-raw", dest="keep_raw", action="store_false",
                   help="WAV болгосны дараа эх аудиог устгаж Drive-ын зай хэмнэх")
    args = p.parse_args()

    paths = Paths(args.root).ensure()
    sources = load_sources(paths)
    if any(not r["path"] for r in sources):
        import yt_dlp  # only needed for rows that must be downloaded
    private = read_csv(paths.private_csv)
    recordings = read_csv(paths.recordings_csv)
    ids = assign_ids(sources, private)
    rec_by_id = {r["recording_id"]: r for r in recordings}

    todo = [r for r in sources if not args.only or r["speaker_id"] == args.only]
    per_spk = defaultdict(float)
    failed = []

    for r in todo:
        rid = ids[key(r)]
        local = local_file(paths, r["path"]) if r["path"] else None
        consent = r.get("consent", "").lower()
        if consent == "no":
            print(f"[skip] {rid}: consent=no")
            continue
        wav = paths.wav16k / f"{rid}.wav"

        if args.probe and local:
            ts, te = parse_time(r.get("trim_start")), parse_time(r.get("trim_end"))
            dur = (te or ffprobe_duration(local)) - (ts or 0)
            per_spk[r["speaker_id"]] += dur
            print(f"{rid}  {fmt_h(dur)}  {local.name[:70]}")
            continue
        if args.probe:
            try:
                with yt_dlp.YoutubeDL(ydl_opts(args)) as ydl:
                    info = ydl.extract_info(r["url"], download=False)
            except Exception as e:  # noqa: BLE001 - report and continue with the rest
                failed.append((rid, explain(e)))
                continue
            ts, te = parse_time(r.get("trim_start")), parse_time(r.get("trim_end"))
            dur = (te or info.get("duration") or 0) - (ts or 0)
            per_spk[r["speaker_id"]] += dur
            print(f"{rid}  {fmt_h(dur)}  {info.get('title', '')[:70]}")
            continue

        if wav.exists() and rid in rec_by_id:
            per_spk[r["speaker_id"]] += float(rec_by_id[rid]["duration_sec"] or 0)
            print(f"[have] {rid}")
            continue

        print(f"[get ] {rid}  {local or r['url']}")
        try:
            if local:
                raw, info = local, {"title": local.stem, "duration": round(ffprobe_duration(local), 2)}
            else:
                with yt_dlp.YoutubeDL(ydl_opts(args, str(paths.raw / f"{rid}.%(ext)s"))) as ydl:
                    info = ydl.extract_info(r["url"], download=True)
                raw = paths.raw / f"{rid}.{info['requested_downloads'][0]['ext']}" \
                    if info.get("requested_downloads") else next(paths.raw.glob(f"{rid}.*"))
            ts, te = parse_time(r.get("trim_start")), parse_time(r.get("trim_end"))
            to_wav(raw, wav, ts, te)
        except Exception as e:  # noqa: BLE001
            failed.append((rid, explain(e)))
            continue

        dur = ffprobe_duration(wav)
        per_spk[r["speaker_id"]] += dur
        rec = {
            "recording_id": rid, "speaker_id": r["speaker_id"], "source_url": r.get("url", ""),
            "gender": r.get("gender", ""), "age_group": r.get("age_group", ""),
            "consent": consent or "pending", "license": r.get("license", ""),
            "trim_start": r.get("trim_start", ""), "trim_end": r.get("trim_end", ""),
            "orig_duration_sec": info.get("duration", ""), "duration_sec": f"{dur:.2f}",
            # local file paths may carry the teacher's name -> kept only in _private/
            "raw_path": paths.rel(raw) if (args.keep_raw and not local) else "", "wav_path": paths.rel(wav),
            "split": r.get("split", ""), "downloaded_at": dt.datetime.now().isoformat(timespec="seconds"),
            "notes": r.get("notes", ""),
        }
        if not args.keep_raw and not local:  # never delete the user's own files
            raw.unlink(missing_ok=True)
        recordings = upsert(recordings, rec, "recording_id")
        private = upsert(private, {
            "recording_id": rid, "speaker_id": r["speaker_id"], "source_url": key(r),
            "source_path": str(local) if local else "",
            "title": info.get("title", ""), "channel": info.get("channel") or info.get("uploader", ""),
            "upload_date": info.get("upload_date", ""),
        }, "recording_id")
        # write after every file so an interrupted Colab session loses nothing
        write_csv(paths.recordings_csv, recordings, RECORDINGS_COLUMNS)
        write_csv(paths.private_csv, private, PRIVATE_COLUMNS)
        print(f"       -> {paths.rel(wav)}  ({fmt_h(dur)})")

    if not args.probe:
        # ids issued but not yet downloaded must persist too
        for url, rid in ids.items():
            if not any(p["recording_id"] == rid for p in private):
                spk = rid.split("_R")[0]
                private = upsert(private, {"recording_id": rid, "speaker_id": spk, "source_url": url},
                                 "recording_id")
        write_csv(paths.private_csv, private, PRIVATE_COLUMNS)

    print("\n=== Хүн тус бүрийн хугацаа ===")
    total = 0.0
    for spk in sorted(per_spk):
        total += per_spk[spk]
        print(f"  {spk}: {fmt_h(per_spk[spk])}")
    print(f"  НИЙТ: {fmt_h(total)}  (зорилт {TARGET_HOURS:.0f} цаг ярианы; "
          f"VAD-ын дараа ~80-85% үлдэнэ гэж тооцвол ~{TARGET_HOURS / 0.82:.1f} цаг түүхий хэрэгтэй)")
    if failed:
        print("\n[!] Амжилтгүй:")
        for rid, msg in failed:
            print(f"  {rid}: {msg}")
        sys.exit(1)


if __name__ == "__main__":
    main()
