"""Pancreatic CT-CBCT processed cache loader and patient-level fold splits.

Expected data layout (produced by the preprocessing step):

  manifest CSV:  patient_id, pair_id, processed_dir
                 (processed_dir contains moving_ct.npy, fixed_cbct.npy and the
                  five mask .npy files; arrays are (D,H,W)=(128,128,160), 1.5 mm)
  split JSON:    {"seed": 42, "fold": k, "train_patients": [...],
                  "val_patients": [...], "test_patients": [...]}

Each patient contributes exactly two pairs (one planning CT and two CBCTs).
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

MASK_NAMES = (
    "moving_small_bowel", "moving_stomach_duodenum",
    "fixed_small_bowel", "fixed_stomach_duodenum", "voi",
)


class PancreaticDataset(Dataset):
    def __init__(self, rows):
        self.rows = list(rows)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        root = Path(row["processed_dir"])
        item = {
            "patient_id": row["patient_id"],
            "pair_id": row["pair_id"],
            "moving": torch.from_numpy(np.load(root / "moving_ct.npy")).unsqueeze(0),
            "fixed": torch.from_numpy(np.load(root / "fixed_cbct.npy")).unsqueeze(0),
        }
        for name in MASK_NAMES:
            item[name] = torch.from_numpy(np.load(root / f"{name}.npy")).unsqueeze(0).float()
        return item


def load_manifest(path):
    with Path(path).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def load_split(path):
    return json.loads(Path(path).read_text())


def split_datasets(manifest, split):
    """Return {train,val,test} datasets with patient-level splits.

    Raises if any patient contributes a number of pairs other than 2.
    """
    rows = load_manifest(manifest)
    out = {}
    for key in ("train", "val", "test"):
        allowed = set(split[f"{key}_patients"])
        selected = [row for row in rows if row["patient_id"] in allowed]
        counts = {p: sum(row["patient_id"] == p for row in selected) for p in allowed}
        if len(selected) != 2 * len(allowed) or set(counts.values()) != {2}:
            raise RuntimeError(f"patient-level split failure for {key}: {counts}")
        out[key] = PancreaticDataset(selected)
    return out
