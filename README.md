# MARegNet

Reference PyTorch implementation of **MARegNet** — a multi-scale *Gaussian
Correspondence Refinement* (GCR) deformable registration framework — for the
**pancreatic CT–CBCT** experiments reported in the paper.

The released model is the full configuration used for the main results:

- **Backbone**: 3-channel TransMorph (Swin Transformer encoder + convolutional decoder)
  producing a stationary velocity field (SVF).
- **Diffeomorphic integration**: scaling-and-squaring, `K = 7`.
- **Four-level GCR** at `1/8, 1/4, 1/2, 1` of the image size: at each level 27
  sub-voxel candidates `{-0.5, 0, +0.5}^3`, a corresponding-cost posterior and an
  expected fine displacement are computed, and the current displacement field is
  refined by an **increment** (not re-estimated from scratch).
- **FullFusion** (JointGE): full fusion of the appearance cost and the joint
  Gaussian term at every level — this is the 4-scale FullSVF + FullFusion model.
- **MultiScale-FiLM**: zero-initialised FiLM (feature-wise linear modulation)
  conditioning of the full level by the context of levels `1/8–1/2`.
- **CASHCore loss**: MIND-SSC + displacement smoothness + foreground Dice +
  one-sided SDF boundary, at scales `1/4, 1/2, 1` with weights `0.25, 0.5, 1`.
- **Input**: `[moving image, moving small-bowel mask, moving stomach-duodenum
  mask, fixed image]` (moving-side priors). At inference the masks can be zeroed
  without changing any other pathway.
- 47.57 M parameters.

This repository contains **only** the model and the code required to train and
evaluate it on the pancreatic CT–CBCT dataset; the ablation/experiment scripts of
the research tree are intentionally omitted.

## Repository layout

```
train.py                     # train one fold (protocol of the paper)
evaluate.py                  # evaluate a checkpoint (Dice/HD95/NegJac/...)
gcr/
  __init__.py                # GCRFullSVFMultiScaleFiLM wrapper + build_gcr_film()
  multiscale_film.py         # 4-scale FullSVF + FullFusion + multi-scale FiLM
  full_fusion.py             # FullFusion (JointGE) levels
  jointge.py                 # 4-scale JointGE base
  uncertainty_aware.py       # GCR level with uncertainty-aware (Gaussian) posterior
  fullsvf.py                 # FullSVF variant
  svf_variants.py            # SVF level, 27 candidates, integration, warps
  gaussian_variants.py       # Gaussian feature reconstruction / residual
  e2e.py                     # GCR end-to-end base modules
  voxelmorph_dense.py        # dense VoxelMorph baseline (used by HaN-Seg models)
  backbones.py               # 3-channel TransMorph + GCR-GE wrappers
  losses.py                  # MINDSSC + CASHCore loss
  data.py                    # pancreatic CT-CBCT cache dataset + fold splits
  metrics.py                 # Dice/HD95/NegJac/SDlogJ/NCC/GC-3D
TransMorph/                  # backbone (Swin Transformer TransMorph, MIT licence)
configs/
  pancreatic.yaml            # all training/evaluation settings
  splits/fold0.json ... fold4.json   # patient-level 5-fold splits
requirements.txt
```

## Installation

```bash
python -m pip install -r requirements.txt
```

Requires a CUDA GPU (the reported runs used a single 32 GB GPU; 47.6 M
parameters, batch size 1, AMP).

## Data

The experiments use the public **Pancreatic-CT-CBCT-SEG** dataset (40 patients;
one planning CT and two CBCTs per patient → 80 pairs; `aligned_cbct_*` series).
The raw data and the preprocessed caches are **not** redistributed here.

Preprocessing (per the paper):

1. Standardise the planning CT and the two CBCTs to the patient frame
   (`moving = planning CT`, `fixed = CBCT`).
2. Resample CT / CBCT and the masks (small bowel, stomach-duodenum, VOI) to
   `128 × 128 × 160` with `1.5 mm` isotropic spacing.
3. Write one directory per pair with:

   ```
   <processed_dir>/
     moving_ct.npy            (D,H,W) = (128,128,160), float
     fixed_cbct.npy           (D,H,W)
     moving_small_bowel.npy   binary mask
     moving_stomach_duodenum.npy
     fixed_small_bowel.npy
     fixed_stomach_duodenum.npy
     voi.npy
   ```

4. Create `data/processed_pair_manifest.csv` with columns
   `patient_id, pair_id, processed_dir` (see `gcr/data.py`).

The five patient-level folds are provided in `configs/splits/` (seed 42, each
patient’s two CBCT pairs stay in the same fold; every patient contributes exactly
two test pairs in its fold).

## Training

```bash
# one fold (train 100 epochs, select best checkpoint on validation macro DSC)
python train.py --fold 0 \
  --manifest data/processed_pair_manifest.csv \
  --split configs/splits/fold0.json \
  --out runs/pancreatic/fold0 --gpu 0

# quick smoke test (one forward/backward, no training)
python train.py --fold 0 --manifest data/processed_pair_manifest.csv \
  --split configs/splits/fold0.json --out runs/pancreatic/fold0_smoke --smoke-only
```

Training protocol (identical to the reported results): 100 epochs, Adam
(`lr = 1e-4`, `amsgrad = True`), batch size 1, AMP, seed 42, CASHCore loss.
A fold run needs a full GPU day-scale budget depending on the machine.

Without data you can still check the architecture:

```python
import torch, gcr
model = gcr.build_gcr_film("cpu", (32, 32, 32))   # full size is (128, 160) inside D=128
x = torch.randn(1, 4, 32, 32, 32)
warped, flow, aux = model(x, return_aux=True)
```

## Evaluation

```bash
python evaluate.py \
  --checkpoint runs/pancreatic/fold0/checkpoints/best_model.pth \
  --fold 0 --manifest data/processed_pair_manifest.csv \
  --split configs/splits/fold0.json \
  --out runs/pancreatic/fold0/best --gpu 0
```

Outputs `per_pair.csv`, `per_patient.csv`, `summary.json` with: Dice / HD95 for
small bowel and stomach-duodenum, their macro averages, negative-Jacobian
percentage, SDlogJ, NCC and GC-3D. Patient-level mean ± SD across the five folds
is the aggregation used in the paper.

## Results (pancreatic CT–CBCT, 5 folds, 40 patients)

Patient-level mean ± SD, epoch-100 checkpoints (`FullFusion + MultiScale-FiLM`):

| Method | Macro DSC | Macro HD95 (mm) |
|---|---:|---:|
| Rigid (affine/rigid baseline) | 0.5585 ± 0.0842 | 21.71 ± 7.78 |
| VoxelMorph | 0.5663 ± 0.0823 | 20.50 ± 7.37 |
| TransMorph | 0.5599 ± 0.0835 | 21.62 ± 7.54 |
| CASHNet | 0.5969 ± 0.0763 | 19.69 ± 6.63 |
| LKU-Net | 0.5662 ± 0.0808 | 20.62 ± 7.34 |
| MambaMorph | 0.5946 ± 0.0778 | 19.99 ± 7.26 |
| GCR-GE-MIND | 0.6218 ± 0.0747 | 19.95 ± 7.30 |
| **MARegNet (best checkpoint)** | **0.6236 ± 0.0789** | **19.28 ± 7.18** |
| MARegNet (epoch 100) | 0.6168 ± 0.0749 | 19.35 ± 6.70 |

The best checkpoint is selected by validation macro DSC (ties: lower macro
HD95). See `configs/pancreatic.yaml` for all settings.

## Licence and acknowledgements

- This code is released under the MIT licence (see `LICENSE`).
- The Swin-Transformer backbone is adapted from
  [TransMorph](https://github.com/junyuchen245/TransMorph_Transformer_for_Medical_Image_Registration)
  (Chen et al., *Medical Image Analysis* 2022, MIT licence; see
  `TransMorph/LICENSE`). The only change is that the two convolutional image
  skips accept 3 input channels to match the `[moving, mask, fixed]` input.
- The MIND-SSC descriptor follows the released CASHNet implementation.
