"""Stage 4b: rule baseline. Scores every token with p(remove) and a reason.

Rules (deliberately simple and explainable - this is the comparison point for the model):
  FILLER     token matches the filler lexicon (аан, өө, ммм ...)            p = 0.95
  REPEAT     token equals the NEXT token (keep the last of a repetition)    p = 0.90
  DISCOURSE  за / тэгээд / нөгөө next to a filler,
             a repetition or a pause > 0.5 s                                p = 0.80
             otherwise                                                      p = 0.30
  GAP        speech that Whisper did not transcribe, 0.15-1.2 s long        p = 0.70
             (below the default threshold 0.75: may be a real word, so it is
              reported but not cut unless --cut-gaps; precision over recall)
  KEEP       everything else                                               p = 0.02
Long pauses are handled in decide.py, not here.
"""
from __future__ import annotations

# narrower than the annotation DISCOURSE list on purpose: "энэ" is far too often a real word
CUTTABLE_DISCOURSE = {"за", "тэгээд", "нөгөө"}


def score(toks: list[dict], cut_gaps: bool = False) -> None:
    for i, t in enumerate(toks):
        prev = toks[i - 1] if i > 0 else None
        nxt = toks[i + 1] if i + 1 < len(toks) else None
        if t["is_gap"]:
            ok = 0.15 <= t["duration"] <= 1.2
            t["p_remove"], t["reason"] = (0.80 if cut_gaps else 0.70) if ok else 0.10, "GAP"
        elif t["is_filler"]:
            t["p_remove"], t["reason"] = 0.95, "FILLER"
        elif t["repeat_next"]:
            t["p_remove"], t["reason"] = 0.90, "REPEAT"
        elif t["norm"] in CUTTABLE_DISCOURSE:
            near = any(x is not None and (x["is_filler"] or x["is_gap"] or x["repeat_next"] or x["is_repeat"])
                       for x in (prev, nxt))
            paused = t["pause_before"] > 0.5 or t["pause_after"] > 0.5
            t["p_remove"], t["reason"] = (0.80, "DISCOURSE") if (near or paused) else (0.30, "DISCOURSE")
        else:
            t["p_remove"], t["reason"] = 0.02, "KEEP"
