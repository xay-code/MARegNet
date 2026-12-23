"""Evaluation metrics for MARegNet (pancreatic CT-CBCT protocol).

Per pair: Dice / HD95 for the two labelled structures (small bowel, stomach-
duodenum), their macro average, negative-Jacobian percentage, SDlogJ, NCC and
3-D gradient correlation (GC-3D) of the warped moving image vs. fixed image.
"""
from __future__ import annotations

import math

import numpy as np
import torch
from scipy.ndimage import binary_erosion, distance_transform_edt

from gcr.losses import model_input
from TransMorph.models.jacobian import jacobian_determinant_dhw
from TransMorph.models.ldrnet import SpatialTransformer

SPACING = (1.5, 1.5, 1.5)


def _dice(a, b):
    denom = a.sum() + b.sum()
    return float(2.0 * (a & b).sum() / denom) if denom else float("nan")


def _hd95(a, b, spacing=SPACING):
    if not a.any() or not b.any():
        return float("nan")
    sa = a & ~binary_erosion(a)
    sb = b & ~binary_erosion(b)
    da = distance_transform_edt(~sb, sampling=spacing)[sa]
    db = distance_transform_edt(~sa, sampling=spacing)[sb]
    return float(max(np.percentile(da, 95), np.percentile(db, 95)))


def _ncc(warped, fixed, mask):
    m = mask > 0.5
    if m.sum() < 2:
        return float("nan")
    a = warped[m].astype(np.float64)
    b = fixed[m].astype(np.float64)
    a = a - a.mean()
    b = b - b.mean()
    denom = math.sqrt(float((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / denom) if denom > 0 else float("nan")


def _gc3d(warped, fixed, mask):
    """Gradient correlation of two 3-D images inside mask (cosine similarity)."""

    def grads(vol):
        g = np.gradient(vol.astype(np.float64))
        return g  # list of (D,H,W) arrays

    gw, gf = grads(warped), grads(fixed)
    num = sum(gw[i] * gf[i] for i in range(3))
    sw = sum(gw[i] ** 2 for i in range(3))
    sf = sum(gf[i] ** 2 for i in range(3))
    inside = (mask > 0.5)
    ok = inside & (sw > 1e-12) & (sf > 1e-12)
    if ok.sum() == 0:
        return float("nan")
    return float((num[ok] / np.sqrt(sw[ok] * sf[ok])).mean())


@torch.inference_mode()
def evaluate(model, loader, device, spacing=SPACING):
    model.eval()
    nearest = SpatialTransformer(tuple(loader.dataset[0]["moving"].shape[1:]), "nearest").to(device)
    rows = []
    for batch in loader:
        warped, flow, _ = model(model_input(batch, device), return_aux=True)
        det = jacobian_determinant_dhw(flow)[0].detach().cpu().numpy()
        fixed_np = batch["fixed"][0, 0].numpy()
        warped_np = warped[0, 0].detach().cpu().numpy()
        voi = batch["voi"][0, 0].numpy()
        dsc, hd = {}, {}
        for short, moving_key, fixed_key in (
                ("small_bowel", "moving_small_bowel", "fixed_small_bowel"),
                ("stomach_duodenum", "moving_stomach_duodenum", "fixed_stomach_duodenum")):
            wm = nearest(batch[moving_key].to(device), flow)[0, 0].cpu().numpy() > 0.5
            fm = batch[fixed_key][0, 0].numpy() > 0.5
            dsc[short] = _dice(wm, fm)
            hd[short] = _hd95(wm, fm, spacing)
        rows.append({
            "patient_id": batch["patient_id"][0],
            "pair_id": batch["pair_id"][0],
            "small_bowel_dsc": dsc["small_bowel"],
            "small_bowel_hd95_mm": hd["small_bowel"],
            "stomach_duodenum_dsc": dsc["stomach_duodenum"],
            "stomach_duodenum_hd95_mm": hd["stomach_duodenum"],
            "macro_dsc": float(np.nanmean([dsc["small_bowel"], dsc["stomach_duodenum"]])),
            "macro_hd95_mm": float(np.nanmean([hd["small_bowel"], hd["stomach_duodenum"]])),
            "neg_jacobian_pct": float((det <= 0).mean() * 100),
            "sdlogj": float(np.std(np.log(det[det > 0]))) if (det > 0).any() else float("nan"),
            "ncc": _ncc(warped_np, fixed_np, voi),
            "gc3d": _gc3d(warped_np, fixed_np, voi),
        })
    return rows


def patient_level(rows):
    patients = sorted({r["patient_id"] for r in rows})
    numeric = [k for k, v in rows[0].items() if k not in ("patient_id", "pair_id")
               and isinstance(v, (int, float))]
    out = []
    for pid in patients:
        sub = [r for r in rows if r["patient_id"] == pid]
        entry = {"patient_id": pid}
        for key in numeric:
            values = np.asarray([r[key] for r in sub], dtype=float)
            entry[key] = float(np.nanmean(values))
        out.append(entry)
    return out


def summarize(rows, keys=None):
    keys = keys or [k for k, v in rows[0].items()
                    if k not in ("patient_id", "pair_id") and isinstance(v, (int, float))]
    return {key: float(np.nanmean([r[key] for r in rows])) for key in keys}
