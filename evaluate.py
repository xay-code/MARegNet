#!/usr/bin/env python3
"""Evaluate a trained MARegNet checkpoint on the pancreatic CT-CBCT test split.

Writes per-pair and per-patient metrics (Dice/HD95 for small bowel and
stomach-duodenum, macro averages, NegJac%, SDlogJ, NCC, GC-3D).

Example:
  python evaluate.py --checkpoint runs/pancreatic/fold0/checkpoints/best_model.pth \
      --fold 0 --manifest data/processed_pair_manifest.csv \
      --split configs/splits/fold0.json --out runs/pancreatic/fold0/best --gpu 0
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from gcr import build_gcr_film
from gcr.data import load_split, split_datasets
from gcr.metrics import evaluate as evaluate_pairs
from gcr.metrics import patient_level, summarize

SIZE = (128, 128, 160)


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--manifest", default="data/processed_pair_manifest.csv")
    parser.add_argument("--split", default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--split-name", default="test", choices=("train", "val", "test"))
    args = parser.parse_args()

    split_path = Path(args.split) if args.split else Path(f"configs/splits/fold{args.fold}.json")
    out = Path(args.out) if args.out else Path(args.checkpoint).parent.parent / "best"
    out.mkdir(parents=True, exist_ok=True)
    torch.cuda.set_device(args.gpu)
    device = torch.device(f"cuda:{args.gpu}")

    split = load_split(split_path)
    data = split_datasets(args.manifest, split)
    loader = DataLoader(data[args.split_name], 1, shuffle=False, num_workers=0,
                        pin_memory=True)

    model = build_gcr_film(device, SIZE)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(state["state_dict"] if "state_dict" in state else state)
    epoch = state.get("epoch") if isinstance(state, dict) else None
    rows = evaluate_pairs(model, loader, device)
    patients = patient_level(rows)
    write_csv(out / "per_pair.csv", rows)
    write_csv(out / "per_patient.csv", patients)
    summary = {
        "epoch": epoch,
        "split": args.split_name,
        "n_pairs": len(rows),
        "n_patients": len(patients),
        "pair_level": summarize(rows),
        "patient_level": summarize(patients),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary["patient_level"], indent=2))


if __name__ == "__main__":
    main()
