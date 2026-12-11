"""Stage 4a: neural token classifier (XLM-RoBERTa + numeric features).

Shared by train.py (training / prediction) and clean_video.py --classifier (inference),
so both build exactly the same inputs.
  text     : the word itself, "[GAP]" for untranscribed speech, inside a window of words
  numeric  : log1p(pause_before), log1p(pause_after), log1p(duration), ASR prob,
             is_gap, is_repeat, repeat_next, is_filler (lexicon), is_cuttable_discourse
  head     : [first-subword hidden state ; numeric] -> MLP -> 5 classes
Text alone cannot tell a hesitation "аан" from a stylistic one; the pauses can.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import torch
from torch import nn

from baseline import CUTTABLE_DISCOURSE
from features import GAP

CLASSES = ["KEEP", "FILLER", "REPEAT", "FALSE_START", "DISCOURSE"]
GAP_TOKEN = "[GAP]"
N_NUM = 9


def numeric(t: dict) -> list[float]:
    return [math.log1p(max(0.0, t["pause_before"])), math.log1p(max(0.0, t["pause_after"])),
            math.log1p(max(0.0, t["duration"])), float(t.get("prob") or 0.0), float(t["is_gap"]),
            float(t["is_repeat"]), float(t["repeat_next"]), float(t["is_filler"]),
            float(t["norm"] in CUTTABLE_DISCOURSE)]


def text_of(t: dict) -> str:
    return GAP_TOKEN if t["word"] == GAP else (t["word"] or "_")


class TokenClassifier(nn.Module):
    """encoder_name: HF id for training (downloads pretrained weights once).
    encoder_config: a saved config dir for inference - builds the same network offline, and the
    trained weights then come from model.pt, so the HF hub is not needed after training."""

    def __init__(self, encoder_name: str | None = None, n_classes: int = len(CLASSES),
                 vocab_size: int | None = None, encoder_config: str | Path | None = None):
        super().__init__()
        from transformers import AutoConfig, AutoModel
        if encoder_config:
            self.encoder = AutoModel.from_config(AutoConfig.from_pretrained(str(encoder_config)))
        else:
            self.encoder = AutoModel.from_pretrained(encoder_name)
        if vocab_size and vocab_size != self.encoder.get_input_embeddings().num_embeddings:
            self.encoder.resize_token_embeddings(vocab_size)
        h = self.encoder.config.hidden_size
        self.head = nn.Sequential(nn.Linear(h + N_NUM, 256), nn.GELU(), nn.Dropout(0.1), nn.Linear(256, n_classes))

    def forward(self, input_ids, attention_mask, first_idx, num):
        hid = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        # gather the first sub-token of every word: [B, W, H]
        idx = first_idx.clamp(min=0).unsqueeze(-1).expand(-1, -1, hid.size(-1))
        word_h = torch.gather(hid, 1, idx)
        return self.head(torch.cat([word_h, num], dim=-1))


def windows(n: int, size: int, stride: int) -> list[tuple[int, int]]:
    if n <= size:
        return [(0, n)]
    out = [(s, s + size) for s in range(0, n - size + 1, stride)]
    if out[-1][1] < n:
        out.append((n - size, n))
    return out


def encode(tokenizer, toks: list[dict], max_len: int):
    """One window -> tensors. Words whose first sub-token was truncated get first_idx = -1."""
    enc = tokenizer([text_of(t) for t in toks], is_split_into_words=True, truncation=True,
                    max_length=max_len, return_tensors="pt")
    first = [-1] * len(toks)
    for pos, wid in enumerate(enc.word_ids(0)):
        if wid is not None and first[wid] == -1:
            first[wid] = pos
    return enc["input_ids"][0], enc["attention_mask"][0], torch.tensor(first), \
        torch.tensor([numeric(t) for t in toks], dtype=torch.float)


def collate(items: list[tuple]):
    L = max(x[0].size(0) for x in items)
    W = max(x[2].size(0) for x in items)
    B = len(items)
    ids = torch.full((B, L), 1, dtype=torch.long)  # pad id fixed later by caller if needed
    att = torch.zeros((B, L), dtype=torch.long)
    first = torch.full((B, W), -1, dtype=torch.long)
    num = torch.zeros((B, W, N_NUM))
    lab = torch.full((B, W), -100, dtype=torch.long)
    for b, it in enumerate(items):
        i, a, f, n = it[:4]
        ids[b, :i.size(0)], att[b, :a.size(0)], first[b, :f.size(0)], num[b, :n.size(0)] = i, a, f, n
        if len(it) > 4:
            lab[b, :it[4].size(0)] = it[4]
    lab[first < 0] = -100
    return ids, att, first, num, lab


@torch.no_grad()
def predict_probs(model, tokenizer, toks: list[dict], size: int, stride: int, max_len: int,
                  device: str, batch: int = 16) -> torch.Tensor:
    """[n_words, n_classes] class probabilities; overlapping windows are averaged."""
    model.eval()
    n = len(toks)
    acc = torch.zeros((n, len(CLASSES)))
    cnt = torch.zeros(n)
    wins = windows(n, size, stride) if n else []
    for k in range(0, len(wins), batch):
        chunk = wins[k:k + batch]
        items = [encode(tokenizer, toks[a:b], max_len) for a, b in chunk]
        ids, att, first, num, _ = collate(items)
        ids[att == 0] = tokenizer.pad_token_id
        with torch.autocast("cuda", dtype=torch.float16, enabled=device.startswith("cuda")):
            logits = model(ids.to(device), att.to(device), first.to(device), num.to(device))
        prob = logits.float().softmax(-1).cpu()
        for j, (a, b) in enumerate(chunk):
            ok = first[j, :b - a] >= 0
            idx = torch.arange(a, b)[ok]
            acc[idx] += prob[j, :b - a][ok]
            cnt[idx] += 1
    acc[cnt == 0] = torch.tensor([1.0] + [0.0] * (len(CLASSES) - 1))  # never seen -> KEEP
    cnt[cnt == 0] = 1
    return acc / cnt.unsqueeze(-1)


def apply_repeat_rule(toks: list[dict], probs: torch.Tensor, p: float = 0.95) -> torch.Tensor:
    """Hybrid scoring: let the rule decide repetitions, the network decide the rest.

    "the next word is the same word" is fully determined by the text, so there is nothing for a
    network to learn there - and in practice it learns it badly, because one binary feature sits
    next to 768 dimensions of sentence meaning. Where the rule fires, its verdict replaces the
    network's. Everything context-dependent (DISCOURSE above all) stays with the network."""
    row = torch.zeros(len(CLASSES))
    row[CLASSES.index("KEEP")], row[CLASSES.index("REPEAT")] = 1 - p, p
    for i, t in enumerate(toks):
        if t.get("repeat_next"):
            probs[i] = row
    return probs


def pick_device(device: str = "auto") -> str:
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


class Scorer:
    """Loads a trained model dir (train.py output) and scores a token list in place."""

    def __init__(self, model_dir: str | Path, device: str = "auto"):
        import os
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        from transformers import AutoTokenizer
        model_dir = Path(model_dir)
        self.cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        self.tok = AutoTokenizer.from_pretrained(str(model_dir / "tokenizer"))
        self.device = pick_device(device)
        self.model = TokenClassifier(encoder_config=model_dir / "encoder_config", vocab_size=len(self.tok))
        self.model.load_state_dict(torch.load(model_dir / "model.pt", map_location="cpu"))
        self.model.to(self.device).eval()
        self.threshold = float(self.cfg.get("threshold", 0.75))

    def probs(self, toks: list[dict]) -> torch.Tensor:
        return predict_probs(self.model, self.tok, toks, self.cfg["window"], self.cfg["stride"],
                             self.cfg["max_len"], self.device)

    def score(self, toks: list[dict], hybrid: bool = True) -> None:
        p = self.probs(toks)
        if hybrid:
            apply_repeat_rule(toks, p)
        for t, row in zip(toks, p):
            t["p_remove"] = float(1 - row[0])
            t["reason"] = CLASSES[1 + int(row[1:].argmax())]
            t["class_probs"] = [round(float(x), 4) for x in row]
