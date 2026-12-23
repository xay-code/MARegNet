#!/usr/bin/env python3
"""Train MARegNet (4-scale FullSVF + FullFusion + multi-scale FiLM) on
pancreatic CT-CBCT.

Protocol used for the reported results:
  100 epochs, Adam(lr=1e-4, amsgrad=True), batch size 1, AMP, seed 42,
  CASHCore loss, best checkpoint selected by validation macro DSC (ties broken
  by lower macro HD95); 5 patient-level folds (one fold per run).

Example:
  python train.py --fold 0 \
      --manifest data/processed_pair_manifest.csv \
      --split configs/splits/fold0.json \
      --out runs/pancreatic/fold0 --gpu 0
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import optim
from torch.utils.data import DataLoader

from gcr import build_gcr_film
from gcr.data import load_split, split_datasets
from gcr.losses import MINDSSC, cashcore_loss
from gcr.metrics import evaluate as evaluate_pairs
from gcr.metrics import summarize

SIZE = (128, 128, 160)
SEED = 42


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    keys = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def epoch(model, loader, opt, scaler, device, mind, training):
    model.train(training)
    totals, count = {}, 0
    for batch in loader:
        if training:
            opt.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training), torch.cuda.amp.autocast(True):
            values = cashcore_loss(model, batch, device, mind)
        if not torch.isfinite(values["total"]):
            raise RuntimeError("non-finite loss")
        if training:
            scaler.scale(values["total"]).backward()
            scaler.unscale_(opt)
            if any(p.grad is not None and not torch.isfinite(p.grad).all()
                   for p in model.parameters()):
                raise RuntimeError("non-finite gradient")
            scaler.step(opt)
            scaler.update()
        for key in ("total", "image", "smooth", "segmentation", "boundary"):
            totals[key] = totals.get(key, 0) + float(values[key].detach())
        count += 1
    return {key: value / count for key, value in totals.items()}


def save(path, model, opt, scaler, number, best, generator):
    torch.save({
        "epoch": number, "state_dict": model.state_dict(),
        "optimizer": opt.state_dict(), "scaler": scaler.state_dict(),
        "best": best, "generator_state": generator.get_state(),
    }, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=int, default=0, choices=range(5))
    parser.add_argument("--manifest", default="data/processed_pair_manifest.csv")
    parser.add_argument("--split", default=None,
                        help="fold split JSON (default: configs/splits/fold{FOLD}.json)")
    parser.add_argument("--out", default=None,
                        help="output directory (default: runs/pancreatic/fold{FOLD})")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke-only", action="store_true")
    args = parser.parse_args()

    split_path = Path(args.split) if args.split else Path(f"configs/splits/fold{args.fold}.json")
    out = Path(args.out) if args.out else Path(f"runs/pancreatic/fold{args.fold}")
    for name in ("checkpoints", "logs", "epoch100", "best"):
        (out / name).mkdir(parents=True, exist_ok=True)
    torch.cuda.set_device(args.gpu)
    device = torch.device(f"cuda:{args.gpu}")

    split = load_split(split_path)
    data = split_datasets(args.manifest, split)
    generator = torch.Generator().manual_seed(SEED)
    loaders = {key: DataLoader(
        value, 1, shuffle=key == "train",
        generator=generator if key == "train" else None, num_workers=0, pin_memory=True)
        for key, value in data.items()}

    torch.manual_seed(SEED)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    model = build_gcr_film(device, SIZE)
    mind = MINDSSC().to(device)

    # smoke test: one forward/backward on the first training pair
    probe = next(iter(loaders["train"]))
    values = cashcore_loss(model, probe, device, mind)
    model.zero_grad(set_to_none=True)
    values["total"].backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    smoke = {
        "finite": bool(torch.isfinite(values["total"])),
        "flow_shape": list(values["flow"].shape),
        "nonzero_gradient": bool(grads and any(g.abs().sum() > 0 for g in grads)),
        "loss": float(values["total"].detach()),
        "components": {k: float(values[k].detach())
                       for k in ("image", "smooth", "segmentation", "boundary")},
        "parameters": sum(p.numel() for p in model.parameters()),
    }
    (out / "smoke_test.json").write_text(json.dumps(smoke, indent=2) + "\n")
    assert smoke["finite"] and smoke["nonzero_gradient"]
    assert smoke["flow_shape"] == [1, 3, *SIZE]
    if args.smoke_only:
        print(json.dumps(smoke, indent=2), flush=True)
        return

    del model, values, grads
    torch.cuda.empty_cache()
    generator.manual_seed(SEED)
    model = build_gcr_film(device, SIZE)
    opt = optim.Adam(model.parameters(), lr=1e-4, amsgrad=True)
    scaler = torch.cuda.amp.GradScaler(True)

    best = {"macro_dsc": -math.inf, "macro_hd95_mm": math.inf, "epoch": -1}
    train_rows, val_rows = [], []
    start_epoch = 1
    last = out / "checkpoints/last_model.pth"
    if args.resume and last.exists():
        state = torch.load(last, map_location="cpu", weights_only=False)
        model.load_state_dict(state["state_dict"])
        opt.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        best = state["best"]
        generator.set_state(state["generator_state"].cpu())
        start_epoch = int(state["epoch"]) + 1

    config = {
        "model": "MARegNet",
        "loss": "CASHCore: 0.25/0.5/1.0 MIND + displacement smoothness + "
                "foreground Dice + 0.001 one-sided SDF boundary",
        "foreground": "SB/SD union", "fold": args.fold, "seed": SEED,
        "epochs": args.epochs, "optimizer": "Adam(lr=1e-4,amsgrad=True)",
        "amp": True, "split": str(split_path),
        "selection": "highest validation macro DSC, ties -> lower macro HD95",
    }
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    started = time.time()
    for number in range(start_epoch, args.epochs + 1):
        tick = time.time()
        tr = epoch(model, loaders["train"], opt, scaler, device, mind, True)
        va = epoch(model, loaders["val"], None, scaler, device, mind, False)
        summary = summarize(evaluate_pairs(model, loaders["val"], device))
        better = (summary["macro_dsc"] > best["macro_dsc"]
                  or (summary["macro_dsc"] == best["macro_dsc"]
                      and summary["macro_hd95_mm"] < best["macro_hd95_mm"]))
        if better:
            best = {"macro_dsc": summary["macro_dsc"],
                    "macro_hd95_mm": summary["macro_hd95_mm"], "epoch": number}
        train_rows.append({"epoch": number, "seconds": time.time() - tick, **tr})
        val_rows.append({"epoch": number, **va, **summary})
        save(last, model, opt, scaler, number, best, generator)
        if better:
            save(out / "checkpoints/best_model.pth", model, opt, scaler, number, best, generator)
        write_csv(out / "logs/train.csv", train_rows)
        write_csv(out / "logs/val.csv", val_rows)
        print(f"fold={args.fold} epoch={number}/{args.epochs} "
              f"macro={summary['macro_dsc']:.5f} best={best['epoch']}", flush=True)

    (out / "run_status.json").write_text(json.dumps({
        "stage": "complete", "epoch": args.epochs, "best_epoch": best["epoch"],
        "wall_seconds": time.time() - started,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
