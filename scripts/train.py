"""Stage 5: train the neural classifier on your annotation, tune the threshold, predict.

Input : data/labeled/done/SPKxx.csv (finished tables; the split column says train/val/test)
Output: models/<name>/model.pt, config.json, encoder_config/, tokenizer/, train_log.json
        data/predictions/<name>/SPKxx.csv (idx, p_remove, pred_label) for val + test speakers
        data/predictions/<name>/meta.json (threshold chosen on val)

Usage:
    python train.py                                  # xlm-roberta-base, 6 epochs
    python train.py --epochs 10 --batch 4            # less GPU memory
    python train.py --predict-only                   # re-predict with an existing model
    python evaluate.py --pred-dir data/predictions/xlmr      # then: test metrics

Design (why):
  * train speakers -> weights, val speakers -> early stopping + threshold, test speakers are
    only predicted, never looked at here (speaker-disjoint, no leakage).
  * windows of --window words (stride half of it) so every word sees left and right context.
  * removal classes get --remove-weight times the loss of KEEP (they are ~5-10% of tokens).
  * threshold = best remove-vs-keep F1 on val among thresholds with precision >= --min-precision
    (a wrong cut hurts more than a missed one), else plain best F1.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

# fragmentation is what usually breaks the last 100 MB on a 6 GB card; must precede torch
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
from torch import nn

from classifier import (CLASSES, TokenClassifier, apply_repeat_rule, collate, encode,
                        pick_device, predict_probs, windows)
from common import Paths, add_root_arg, read_csv, write_csv
from features import table_runs

LABEL_ID = {c: i for i, c in enumerate(CLASSES)}


def log(msg: str) -> None:
    print(msg, flush=True)


def load_runs(paths: Paths) -> dict[str, dict]:
    """speaker -> {split, rows, runs:[(toks, rows)]} from the finished tables."""
    done = paths.labeled / "done"
    files = sorted(done.glob("SPK*.csv"))
    if not files:
        sys.exit(f"[!] {paths.rel(done)}/ хоосон. Бүрэн тэмдэглэсэн SPKxx.csv-г todo/-оос тийш хуулна уу.")
    out = {}
    for f in files:
        rows = read_csv(f)
        if not rows:
            continue
        bad = [r["idx"] for r in rows if (r.get("label") or "KEEP").strip().upper() not in LABEL_ID]
        if bad:
            sys.exit(f"[!] {f.name}: үл мэдэгдэх label, idx {bad[:10]}")
        for r in rows:
            r["label"] = (r.get("label") or "KEEP").strip().upper()
        out[f.stem] = {"split": rows[0].get("split", ""), "rows": rows, "runs": table_runs(rows)}
    return out


def make_examples(runs, tokenizer, size: int, stride: int, max_len: int) -> list[tuple]:
    ex = []
    for toks, rows in runs:
        labels = [LABEL_ID[r["label"]] for r in rows]
        for a, b in windows(len(toks), size, stride):
            ids, att, first, num = encode(tokenizer, toks[a:b], max_len)
            ex.append((ids, att, first, num, torch.tensor(labels[a:b])))
    return ex


def sweep(gold_rm: list[bool], p_rm: list[float], min_precision: float) -> dict:
    best, best_any = None, None
    for k in range(1, 20):
        thr = round(0.05 * k, 2)
        pred = [p >= thr for p in p_rm]
        tp = sum(g and q for g, q in zip(gold_rm, pred))
        fp = sum(q and not g for g, q in zip(gold_rm, pred))
        fn = sum(g and not q for g, q in zip(gold_rm, pred))
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        cand = {"threshold": thr, "precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4)}
        if best_any is None or f1 > best_any["f1"]:
            best_any = cand
        if prec >= min_precision and (best is None or f1 > best["f1"]):
            best = cand
    return {**(best or best_any), "precision_floor_met": best is not None}


def predict_speaker(model, tokenizer, spk: dict, cfg: dict, device: str, batch: int = 8,
                    hybrid: bool = False):
    probs = []
    for toks, _ in spk["runs"]:
        p = predict_probs(model, tokenizer, toks, cfg["window"], cfg["stride"], cfg["max_len"],
                          device, batch=batch)
        probs.append(apply_repeat_rule(toks, p) if hybrid else p)
    return torch.cat(probs) if probs else torch.zeros((0, len(CLASSES)))


def evaluate_val(model, tokenizer, val: dict[str, dict], cfg: dict, device: str, min_precision: float,
                 hybrid: bool = False) -> dict:
    gold, p_rm = [], []
    for spk in val.values():
        p = predict_speaker(model, tokenizer, spk, cfg, device, hybrid=hybrid)
        gold += [r["label"] != "KEEP" for r in spk["rows"]]
        p_rm += (1 - p[:, 0]).tolist()
    return sweep(gold, p_rm, min_precision)


def write_predictions(model, tokenizer, speakers: dict[str, dict], cfg: dict, device: str,
                      pred_dir: Path, threshold: float, hybrid: bool = False) -> None:
    pred_dir.mkdir(parents=True, exist_ok=True)
    for name, spk in sorted(speakers.items()):
        p = predict_speaker(model, tokenizer, spk, cfg, device, hybrid=hybrid)
        out = []
        for r, row in zip(spk["rows"], p):
            out.append({"idx": r["idx"], "word": r["word"], "label": r["label"],
                        "p_remove": round(float(1 - row[0]), 4),
                        "pred_label": CLASSES[1 + int(row[1:].argmax())],
                        **{f"p_{c}": round(float(x), 4) for c, x in zip(CLASSES, row)}})
        write_csv(pred_dir / f"{name}.csv", out, list(out[0]) if out else ["idx", "p_remove", "pred_label"])
        log(f"  -> {pred_dir.name}/{name}.csv ({spk['split']}, {len(out)} үг)")
    (pred_dir / "meta.json").write_text(json.dumps({"threshold": threshold, "model": cfg["name"]}, indent=1))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_root_arg(p)
    p.add_argument("--encoder", default="xlm-roberta-base", help="HF загвар (xlm-roberta-large: 6GB-д багтахгүй)")
    p.add_argument("--name", default="xlmr", help="models/<name>, data/predictions/<name>")
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--batch", type=int, default=4, help="GPU санах ой бага бол 2")
    p.add_argument("--grad-accum", type=int, default=2, help="үр дүнгийн багц = batch x grad-accum")
    p.add_argument("--lr", type=float, default=3e-5, help="encoder-ийн lr (head: x30)")
    p.add_argument("--window", type=int, default=48, help="нэг цонхонд хэдэн үг")
    p.add_argument("--max-len", type=int, default=192, help="sub-token дээд урт")
    p.add_argument("--remove-weight", type=float, default=4.0, help="хасах ангиллын loss жин (KEEP=1)")
    p.add_argument("--min-precision", type=float, default=0.80)
    p.add_argument("--patience", type=int, default=2, help="val F1 сайжрахгүй бол хэдэн epoch хүлээх")
    p.add_argument("--seed", type=int, default=13)
    p.add_argument("--train-embeddings", action="store_true",
                   help="үгийн embedding-ийг ч сургана (XLM-R-д +2.3 ГБ, 6 ГБ картад багтахгүй)")
    p.add_argument("--no-checkpointing", action="store_true", help="хурдан боловч санах ой их иднэ")
    p.add_argument("--device", default="auto")
    p.add_argument("--hybrid", action="store_true",
                   help="давталтыг дүрмээр шийдэж, бусдыг загвараар (data/predictions/<name>_hybrid)")
    p.add_argument("--predict-only", action="store_true")
    args = p.parse_args()

    paths = Paths(args.root)
    model_dir = paths.root / "models" / args.name
    pred_dir = paths.data / "predictions" / (args.name + "_hybrid" if args.hybrid else args.name)
    device = pick_device(args.device)
    speakers = load_runs(paths)
    by_split = {s: {k: v for k, v in speakers.items() if v["split"] == s} for s in ("train", "val", "test")}
    log("Тэмдэглэгээ: " + ", ".join(f"{s} {sorted(v)}" for s, v in by_split.items()))

    from transformers import AutoTokenizer

    if args.predict_only:
        cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        tok = AutoTokenizer.from_pretrained(str(model_dir / "tokenizer"))
        model = TokenClassifier(encoder_config=model_dir / "encoder_config", vocab_size=len(tok))
        model.load_state_dict(torch.load(model_dir / "model.pt", map_location="cpu"))
        model.to(device)
        write_predictions(model, tok, {**by_split["val"], **by_split["test"]}, cfg, device, pred_dir,
                          cfg["threshold"], hybrid=args.hybrid)
        return

    if not by_split["train"]:
        sys.exit("[!] train хүн done/-д алга. Сургахад дор хаяж train-ийн 2-3 хүний хүснэгт хэрэгтэй.")
    if not by_split["val"]:
        log("[!] val хүн алга: early stopping, threshold тааруулалт хийхгүй (threshold 0.75, бүх epoch).")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    stride = max(1, args.window // 2)
    cfg = {"name": args.name, "encoder": args.encoder, "window": args.window, "stride": stride,
           "max_len": args.max_len, "classes": CLASSES, "threshold": 0.75}

    tok = AutoTokenizer.from_pretrained(args.encoder)
    if not getattr(tok, "is_fast", False):
        sys.exit("[!] fast tokenizer хэрэгтэй (pip install tokenizers)")
    model = TokenClassifier(args.encoder, vocab_size=len(tok)).to(device)
    if not args.train_embeddings:
        # XLM-R keeps ~2/3 of its weights in the 250k-word embedding table. Frozen, it needs no
        # gradient and no Adam state, which is what makes the model fit in 6 GB.
        model.encoder.get_input_embeddings().requires_grad_(False)
    if not args.no_checkpointing and hasattr(model.encoder, "gradient_checkpointing_enable"):
        model.encoder.gradient_checkpointing_enable()
        model.encoder.config.use_cache = False

    train_ex = make_examples([r for s in by_split["train"].values() for r in s["runs"]], tok,
                             args.window, stride, args.max_len)
    n_lab = torch.cat([e[4] for e in train_ex]) if train_ex else torch.zeros(0, dtype=torch.long)
    counts = {c: int((n_lab == i).sum()) for i, c in enumerate(CLASSES)}
    log(f"Train цонх: {len(train_ex)}, ангилал (давхардлаар): {counts}")
    weights = torch.tensor([1.0] + [args.remove_weight] * (len(CLASSES) - 1), device=device)
    loss_fn = nn.CrossEntropyLoss(weight=weights, ignore_index=-100)

    trainable = [(n, q) for n, q in model.named_parameters() if q.requires_grad]
    enc_params = [q for n, q in trainable if n.startswith("encoder.")]
    head_params = [q for n, q in trainable if not n.startswith("encoder.")]
    n_all = sum(q.numel() for q in model.parameters())
    n_fit = sum(q.numel() for _, q in trainable)
    log(f"Сургах параметр: {n_fit / 1e6:.1f}M / {n_all / 1e6:.1f}M (эхний нь сурна)")
    opt = torch.optim.AdamW([{"params": enc_params, "lr": args.lr},
                             {"params": head_params, "lr": args.lr * 30}], weight_decay=0.01)
    steps = math.ceil(len(train_ex) / (args.batch * args.grad_accum)) * args.epochs
    warm = max(1, int(0.1 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / warm, max(0.0, (steps - s) / max(1, steps - warm))))
    use_amp = device.startswith("cuda")
    scaler = (torch.amp.GradScaler("cuda", enabled=use_amp) if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler")
              else torch.cuda.amp.GradScaler(enabled=use_amp))

    model_dir.mkdir(parents=True, exist_ok=True)
    history, best_f1, bad_epochs, t0 = [], -1.0, 0, time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        random.shuffle(train_ex)
        total = 0.0
        opt.zero_grad(set_to_none=True)
        for step, k in enumerate(range(0, len(train_ex), args.batch), start=1):
            ids, att, first, num, lab = collate(train_ex[k:k + args.batch])
            ids[att == 0] = tok.pad_token_id
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(ids.to(device), att.to(device), first.to(device), num.to(device))
            loss = loss_fn(logits.float().reshape(-1, len(CLASSES)), lab.to(device).reshape(-1))
            total += loss.item() * ids.size(0)
            scaler.scale(loss / args.grad_accum).backward()
            if step % args.grad_accum == 0 or k + args.batch >= len(train_ex):
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_([q for q in model.parameters() if q.requires_grad], 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
            del logits, loss
        rec = {"epoch": ep, "train_loss": round(total / max(1, len(train_ex)), 4),
               "minutes": round((time.time() - t0) / 60, 1)}
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
        if by_split["val"]:
            rec["val"] = evaluate_val(model, tok, by_split["val"], cfg, device, args.min_precision,
                                      hybrid=args.hybrid)
            f1 = rec["val"]["f1"]
        else:
            f1 = ep  # no val: keep the last epoch
        history.append(rec)
        v = rec.get("val")
        log(f"epoch {ep}/{args.epochs}  loss {rec['train_loss']:.4f}" +
            (f"  val P {v['precision']:.3f} R {v['recall']:.3f} F1 {v['f1']:.3f} @thr {v['threshold']}" if v else "") +
            f"  ({rec['minutes']} мин)")
        if f1 > best_f1:
            best_f1, bad_epochs = f1, 0
            if v:
                cfg.update(threshold=v["threshold"], val=v, best_epoch=ep)
            torch.save(model.state_dict(), model_dir / "model.pt")
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                log(f"val F1 {args.patience} epoch сайжирсангүй -> зогслоо")
                break

    tok.save_pretrained(str(model_dir / "tokenizer"))
    model.encoder.config.save_pretrained(str(model_dir / "encoder_config"))
    cfg.update(train_speakers=sorted(by_split["train"]), val_speakers=sorted(by_split["val"]),
               seed=args.seed, epochs_run=len(history), lr=args.lr, batch=args.batch,
               remove_weight=args.remove_weight, min_precision=args.min_precision,
               grad_accum=args.grad_accum, frozen_embeddings=not args.train_embeddings,
               hybrid=args.hybrid,
               train_label_counts=counts)
    (model_dir / "config.json").write_text(json.dumps(cfg, indent=1, ensure_ascii=False), encoding="utf-8")
    (model_dir / "train_log.json").write_text(json.dumps(history, indent=1), encoding="utf-8")
    log(f"-> {paths.rel(model_dir)}/ (шилдэг epoch {cfg.get('best_epoch', len(history))}, threshold {cfg['threshold']})")

    model.load_state_dict(torch.load(model_dir / "model.pt", map_location="cpu"))
    model.to(device)
    write_predictions(model, tok, {**by_split["val"], **by_split["test"]}, cfg, device, pred_dir,
                      cfg["threshold"], hybrid=args.hybrid)
    log(f"Дараа нь: python evaluate.py --pred-dir {paths.rel(pred_dir)}   (test, threshold {cfg['threshold']})")


if __name__ == "__main__":
    main()
