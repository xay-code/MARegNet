# MARegNet

MARegNet (Multi-Organ Anatomy-Guided Registration Network) aligns planning CT scans with daily cone-beam CT (CBCT) scans. This PyTorch implementation covers the pancreatic CT–CBCT experiments.

Planning CT masks of the small bowel and stomach–duodenum guide the initial alignment. Gaussian Correspondence Refinement (GCR) then uses image features to refine the deformation at four scales. Inference requires no CBCT contours.

## Installation

Training and evaluation require a CUDA-enabled GPU.

```bash
python -m pip install -r requirements.txt
```

## Data preparation

Use the [Pancreatic-CT-CBCT-SEG dataset](https://www.cancerimagingarchive.net/collection/pancreatic-ct-cbct-seg/). Pair each planning CT (moving) with each of its two aligned CBCT scans (fixed). Resample the images and masks to `128 × 128 × 160` voxels (D × H × W) at 1.5 mm isotropic spacing.

Save each pair in a separate directory with the following files. The training and evaluation scripts use the fixed masks for supervision and scoring.

```text
moving_ct.npy
moving_small_bowel.npy
moving_stomach_duodenum.npy
fixed_cbct.npy
fixed_small_bowel.npy
fixed_stomach_duodenum.npy
voi.npy
```

Create `data/processed_pair_manifest.csv` with one row per pair. Use the patient IDs in [configs/splits](configs/splits/) and set `processed_dir` to the directory containing the seven arrays.

```csv
patient_id,pair_id,processed_dir
Pancreas-CT-CB_001,001_1,data/processed/001_1
Pancreas-CT-CB_001,001_2,data/processed/001_2
```

## Training

```bash
python train.py --fold 0 --gpu 0
```

Choose a fold from `0` to `4`. The script saves the checkpoint with the highest validation macro Dice score as `best_model.pth`.

## Evaluation

Evaluate the selected checkpoint on the test patients from the same fold.

```bash
python evaluate.py --fold 0 --gpu 0 --checkpoint runs/pancreatic/fold0/checkpoints/best_model.pth
```

Results are saved to `runs/pancreatic/fold0/best/` as `per_pair.csv`, `per_patient.csv` and `summary.json`.

## License

Released under the [MIT License](LICENSE). The backbone is adapted from [TransMorph](https://github.com/junyuchen245/TransMorph_Transformer_for_Medical_Image_Registration) under its [MIT License](TransMorph/LICENSE). The MIND-SSC implementation follows CASHNet.
