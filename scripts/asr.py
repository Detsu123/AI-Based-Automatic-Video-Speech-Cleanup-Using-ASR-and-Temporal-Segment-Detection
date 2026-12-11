"""Step 5: transcribe the VAD segments with Whisper and keep WORD timestamps.

Usage:
    python asr.py --sample 5                 # 5 random segments per speaker: quick quality check
    python asr.py --split test               # only the test speakers
    python asr.py                            # everything not yet transcribed (resumable)
    python asr.py --model medium             # smaller model if GPU memory is short
    python asr.py --backend openai           # openai-whisper (torch) instead of faster-whisper

Comparing models (writes to data/asr/_compare/<tag>/, does NOT touch segments.csv):
    python asr.py --sample 5 --tag large-v3
    python asr.py --sample 5 --tag mn-medium --model models/whisper-medium-mn-10-ct2
    python check_asr.py --tag large-v3 ; python check_asr.py --tag mn-medium

--model accepts a faster-whisper name (large-v3, medium ...) or a local CTranslate2 folder
converted from a Hugging Face fine-tune (see README).

Output: data/asr/SPKxx/<segment_id>.json, and the asr_path column of segments.csv.
Already-transcribed segments are skipped, so you can stop with Ctrl+C and continue later.

Why the prompt: Whisper tends to write "clean" text and silently drop аан/өө/ммм.
A prompt that itself contains fillers nudges it toward verbatim output. check_asr.py
measures whether that worked; never assume it did.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time

from common import SEGMENTS_COLUMNS, Paths, add_root_arg, fmt_h, read_csv, write_csv

DEFAULT_PROMPT = "Аан, за тэгээд, өө, энэ, энэ бол, ммм, нөгөө, ингээд үзье."
CUDA_HINT = (
    "CUDA сан олдсонгүй. GPU ашиглах бол:\n"
    "    pip install nvidia-cublas-cu12 'nvidia-cudnn-cu12==9.*'\n"
    "    export LD_LIBRARY_PATH=$(python -c 'import nvidia.cublas.lib as a, nvidia.cudnn.lib as b;"
    "print(a.__path__[0]+\":\"+b.__path__[0])')\n"
    "Одоохондоо CPU дээр үргэлжлүүлж байна (удаан)."
)


# ---------------------------------------------------------------- backends
class FasterWhisper:
    def __init__(self, model: str, device: str, compute_type: str):
        import ctranslate2
        from faster_whisper import WhisperModel
        if device == "auto":
            device = "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
        if compute_type == "auto":
            # int8_float16 fits large-v3 in ~3 GB VRAM (laptop GPUs have 4-6 GB)
            compute_type = "int8_float16" if device == "cuda" else "int8"
        self.name, self.device, self.compute_type = model, device, compute_type
        self._WhisperModel = WhisperModel
        self.model = WhisperModel(model, device=device, compute_type=compute_type)

    def _fallback_cpu(self):
        print("[!] " + CUDA_HINT, file=sys.stderr)
        self.device, self.compute_type = "cpu", "int8"
        self.model = self._WhisperModel(self.name, device="cpu", compute_type="int8")

    def __call__(self, wav: str, language: str, prompt: str | None, beam: int) -> list[dict]:
        try:
            return self._run(wav, language, prompt, beam)
        except RuntimeError as e:  # missing libcublas/libcudnn shows up only at first decode
            if self.device == "cuda" and any(k in str(e).lower() for k in ("cublas", "cudnn", "cuda")):
                self._fallback_cpu()
                return self._run(wav, language, prompt, beam)
            raise

    def _run(self, wav, language, prompt, beam):
        segs, _ = self.model.transcribe(
            wav, language=language, beam_size=beam, word_timestamps=True,
            initial_prompt=prompt, condition_on_previous_text=False, vad_filter=False)
        out = []
        for s in segs:  # generator: decoding happens here
            out.append({
                "start": round(s.start, 3), "end": round(s.end, 3), "text": s.text.strip(),
                "avg_logprob": round(s.avg_logprob, 4), "no_speech_prob": round(s.no_speech_prob, 4),
                "words": [{"word": w.word.strip(), "start": round(w.start, 3), "end": round(w.end, 3),
                           "prob": round(w.probability, 4)} for w in (s.words or [])],
            })
        return out


class OpenAIWhisper:
    def __init__(self, model: str, device: str, compute_type: str):
        import torch
        import whisper
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.name, self.device, self.compute_type = model, device, "fp16" if device == "cuda" else "fp32"
        self.model = whisper.load_model(model, device=device)

    def __call__(self, wav, language, prompt, beam):
        r = self.model.transcribe(wav, language=language, word_timestamps=True, initial_prompt=prompt,
                                  condition_on_previous_text=False, beam_size=beam,
                                  fp16=self.device == "cuda")
        return [{
            "start": round(s["start"], 3), "end": round(s["end"], 3), "text": s["text"].strip(),
            "avg_logprob": round(s.get("avg_logprob", 0.0), 4),
            "no_speech_prob": round(s.get("no_speech_prob", 0.0), 4),
            "words": [{"word": w["word"].strip(), "start": round(w["start"], 3), "end": round(w["end"], 3),
                       "prob": round(w.get("probability", 0.0), 4)} for w in s.get("words", [])],
        } for s in r["segments"]]


BACKENDS = {"faster": FasterWhisper, "openai": OpenAIWhisper}


# ---------------------------------------------------------------- selection
def select(rows: list[dict], args) -> list[dict]:
    sel = [r for r in rows
           if (not args.split or r.get("split") == args.split)
           and (not args.only or args.only in (r["speaker_id"], r["recording_id"], r["segment_id"]))]
    if args.sample:
        rng = random.Random(0)  # fixed seed: the same sample every run
        by_spk: dict[str, list[dict]] = {}
        for r in sel:
            by_spk.setdefault(r["speaker_id"], []).append(r)
        sel = [r for spk in sorted(by_spk) for r in rng.sample(by_spk[spk], min(args.sample, len(by_spk[spk])))]
    if args.limit:
        sel = sel[:args.limit]
    return sel


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_root_arg(p)
    p.add_argument("--backend", choices=sorted(BACKENDS), default="faster")
    p.add_argument("--model", default="large-v3", help="large-v3 (default), medium, small ...")
    p.add_argument("--device", default="auto", help="auto / cuda / cpu")
    p.add_argument("--compute-type", default="auto", help="faster-whisper: int8_float16, float16, int8 ...")
    p.add_argument("--language", default="mn")
    p.add_argument("--prompt", default=DEFAULT_PROMPT, help="initial prompt (filler-тэй)")
    p.add_argument("--no-prompt", action="store_true", help="prompt ашиглахгүй (харьцуулахад)")
    p.add_argument("--beam-size", type=int, default=5)
    p.add_argument("--split", choices=["train", "val", "test"])
    p.add_argument("--only", help="speaker_id / recording_id / segment_id")
    p.add_argument("--sample", type=int, help="хүн тус бүрээс N санамсаргүй сегмент (seed=0)")
    p.add_argument("--limit", type=int)
    p.add_argument("--force", action="store_true", help="өмнө нь бичвэрлэснийг дахин хийх")
    p.add_argument("--tag", default="", help="модел харьцуулах туршилтын нэр (data/asr/_compare/<tag>/)")
    args = p.parse_args()
    prompt = None if args.no_prompt else args.prompt

    paths = Paths(args.root).ensure()
    rows = read_csv(paths.segments_csv)
    if not rows:
        sys.exit("[!] segments.csv хоосон. Эхлээд segment.py ажиллуулна уу.")
    base = paths.asr / "_compare" / args.tag if args.tag else paths.asr

    def out_path(r: dict):
        return base / r["speaker_id"] / f"{r['segment_id']}.json"

    todo = [r for r in select(rows, args) if args.force or not out_path(r).exists()]
    total_audio = sum(float(r["duration_sec"]) for r in todo)
    print(f"{len(todo)} сегмент, {fmt_h(total_audio)} аудио бичвэрлэнэ.")
    if not todo:
        return

    t0 = time.time()
    asr = BACKENDS[args.backend](args.model, args.device, args.compute_type)
    print(f"model={asr.name} backend={args.backend} device={asr.device} compute={asr.compute_type} "
          f"(ачаалсан {time.time() - t0:.0f} сек)")

    by_id = {r["segment_id"]: r for r in rows}
    done_audio, t_start = 0.0, time.time()
    try:
        for i, r in enumerate(todo, start=1):
            wav = str(paths.abs(r["wav_path"]))
            t = time.time()
            segs = asr(wav, args.language, prompt, args.beam_size)
            out = out_path(r)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps({
                "segment_id": r["segment_id"], "recording_id": r["recording_id"],
                "speaker_id": r["speaker_id"], "duration_sec": float(r["duration_sec"]),
                "offset_sec": float(r["start_sec"]),  # add to word times to get recording time
                "model": asr.name, "backend": args.backend, "language": args.language,
                "prompt": prompt, "text": " ".join(s["text"] for s in segs), "segments": segs,
            }, ensure_ascii=False, indent=1), encoding="utf-8")
            if not args.tag:  # experiments never change the main manifest
                by_id[r["segment_id"]]["asr_path"] = paths.rel(out)
            done_audio += float(r["duration_sec"])
            el = time.time() - t_start
            speed = done_audio / el if el else 0
            eta = (total_audio - done_audio) / speed if speed else 0
            n_words = sum(len(s["words"]) for s in segs)
            print(f"[{i}/{len(todo)}] {r['segment_id']} {float(r['duration_sec']):5.1f}s "
                  f"{n_words:3d} үг  {time.time() - t:4.1f}s  (x{speed:.1f} realtime, үлдсэн ~{fmt_h(eta)})")
            if i % 20 == 0 and not args.tag:  # checkpoint so Ctrl+C loses little
                write_csv(paths.segments_csv, list(by_id.values()), SEGMENTS_COLUMNS)
    except KeyboardInterrupt:
        print("\n[stop] зогсоосон; дахин ажиллуулахад үлдсэнээс нь үргэлжилнэ.")
    finally:
        if not args.tag:
            write_csv(paths.segments_csv, list(by_id.values()), SEGMENTS_COLUMNS)


if __name__ == "__main__":
    main()
