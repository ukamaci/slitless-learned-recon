# Solar Slitless Spectroscopy with Learned Reconstruction

Code and trained models accompanying the paper:

> **Solar Slitless Spectroscopy with Learned Reconstruction**
> Ulas Kamaci & Farzad Kamalabadi, University of Illinois Urbana-Champaign.
> *The Astrophysical Journal* (submitted).

A convolutional U-Net is trained to invert multi-order slitless EUV spectrograph
measurements directly into the three Gaussian line parameters of a dominant
coronal emission line — **intensity, Doppler velocity, and line width** — at the
Fe XII 195.12 Å window. The learned reconstruction is compared against two
classical baselines, **MART** (tomographic) and **1D MAP** (parametric
column-wise inversion), on a held-out set of Hinode/EIS-derived test patches.

This repository contains everything needed to reproduce the paper's quantitative
results (Tables 1–2 and the comparison figures) from the shipped trained models
and evaluation set, plus runnable scripts to rebuild the training dataset from
the raw public EIS observations.

## Repository layout

```
ssrecon/              trimmed library: forward model, U-Net, reconstruction
                      solvers (U-Net / MART / 1D MAP), EIS tools
  templates/          EISPAC two-component fit template (Fe XII 195.12 Å)
models/               7 trained U-Nets (one per (K, gamma) config) + norm_stats.npy
data/
  eis_test_100.npz    100-patch held-out evaluation set (inputs + ground truth)
reproduce/
  run_comparison.py   evaluate U-Net / MART / 1D MAP -> RMSE & bias tables
  make_figures.py     regenerate the comparison figures from the runs
train.py              train a U-Net (reproduces the shipped checkpoints)
build_dataset/        rebuild the full EIS training dataset from scratch
setup.py
```

The full pipeline is **`build_dataset/` → `train.py` → `reproduce/`**; the shipped
models and evaluation set let you skip the first two and reproduce results directly.

## Installation

```bash
git clone https://github.com/ukamaci/slitless-learned-recon slitless-learned-recon
cd slitless-learned-recon
pip install -e .
```

This installs the `ssrecon` package and its dependencies (listed in `setup.py`)
in editable mode, so `import ssrecon` works from anywhere and the scripts at the
repo root (`train.py`, `reproduce/*.py`, `build_dataset/*.py`) run as-is.

A GPU is optional; the U-Net evaluation runs in seconds on CPU. EISPAC is only
needed for the MART baseline (its final spectral fit) and the dataset build.

## Reproducing the paper

### Tables 1 & 2 (RMSE / bias across K and SNR)

Each method is evaluated over all seven `(K, gamma)` configurations:

```bash
python reproduce/run_comparison.py --method unet     # fast (seconds)
python reproduce/run_comparison.py --method mart     # slow (iterative; ~hours)
python reproduce/run_comparison.py --method 1dmap    # slow (iterative; ~hours)
```

Each run writes plain-text summary tables (RMSE/bias per config, comparable
directly against the paper's Tables 1-2), per-patch figures, per-config summaries,
and a `results_summary.pickle` under `reproduce/outputs/<timestamp>_<METHOD>/`.

### Comparison figures

After running all three methods, point `make_figures.py` at the three output
directories:

```bash
python reproduce/make_figures.py \
    --unet-dir  reproduce/outputs/<...>_UNET \
    --mart-dir  reproduce/outputs/<...>_MART \
    --1dmap-dir reproduce/outputs/<...>_1DMAP
```

This produces `recons_final.png`, `joint_scatter.png`, and `bar_charts.png`.

### Notes on reproducibility

- The noiseless configs (`gamma = inf`) are deterministic. The noisy configs
  (`gamma in {10, 20, 30}`) add a fresh Poisson realization at evaluation time,
  so their RMSE/bias vary slightly run-to-run; pass `--seed <int>` to
  `run_comparison.py` to fix the draw.
- One evaluation patch (index 45) is an extreme-intensity outlier
  and is excluded from all reported tables, figures, and metrics (see
  `EXCLUDE_IDX` in `reproduce/run_comparison.py`). The shipped `eis_test_100.npz`
  retains all 100 patches; the exclusion is applied at evaluation time.

## Trained models

`models/` contains one U-Net per evaluated configuration, each a self-describing
folder with `model.pth` and `summary.txt`. `model.pth` is the **final-epoch**
checkpoint (epoch 200), which is what the paper reports — not the
best-validation-loss snapshot:

| Folder | K (detectors) | Training SNR (gamma) |
|---|---|---|
| `unet_K2_noiseless` | 2 | inf |
| `unet_K3_noiseless` | 3 | inf |
| `unet_K4_noiseless` | 4 | inf |
| `unet_K5_noiseless` | 5 | inf |
| `unet_K3_snr10` | 3 | 10 |
| `unet_K3_snr20` | 3 | 20 |
| `unet_K3_snr30` | 3 | 30 |

All share `models/norm_stats.npy` (the dataset normalization statistics; log
z-score for intensity/measurements, z-score for velocity/width).

## Retraining

`train.py` trains a U-Net on a dataset built by `build_dataset/` and writes a
checkpoint plus a `summary.txt` compatible with the evaluation loader, so a
freshly trained model can be dropped into `models/` and evaluated. One model is
trained per `(K, gamma)` configuration; set `numdetectors` (= K) and the noise
settings in the CONFIG block at the top of the script:

```bash
python train.py     # edit CONFIG block for the desired (K, gamma) config
```

Runs land in `training_runs/<name>/`. Training one model takes ~2.5 h on a single
NVIDIA TITAN Xp.

## Rebuilding the dataset

`build_dataset/` regenerates the training corpus from the raw Hinode/EIS
observations (public MSSL mirror, no credentials). See
[build_dataset/README.md](build_dataset/README.md). This is only needed to
retrain; the shipped evaluation set and models suffice for the results above.

## Data availability statement (for the manuscript)

> The code, trained models, and evaluation data supporting this article are
> publicly available at https://github.com/ukamaci/slitless-learned-recon. The training dataset is derived from
> Hinode/EIS Level-2 observations of the Fe XII 195.12 Å window, queried from the
> Hinode Science Data Centre; the exact query and scan list, together with
> scripts to rebuild the dataset, are included in the repository.

## License

GPL-3.0 (inherited from the parent `slitless` codebase). See [LICENSE](LICENSE).

## Citation

```bibtex
@article{kamaci2026learned,
  author  = {Kamaci, Ulas and Kamalabadi, Farzad},
  title   = {Solar Slitless Spectroscopy with Learned Reconstruction},
  journal = {The Astrophysical Journal},
  year    = {2026}
}
```
