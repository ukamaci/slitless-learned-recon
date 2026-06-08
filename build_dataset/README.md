# Building the EIS dataset from scratch

These scripts regenerate the Hinode/EIS training dataset described in the paper
(Section *Dataset*) starting from the raw public observations. The shipped
evaluation set (`../data/eis_test_100.npz`) and trained models (`../models/`) are
already sufficient to reproduce the paper's tables and figures — you only need
this pipeline if you want to rebuild the full training corpus.

## What it does

| Script | Role |
|---|---|
| `meta/file_names.txt` | The 2,383 Hinode/EIS Active-Region rasters returned by the SDC query. |
| `meta/search_query.txt` | The exact Hinode Science Data Centre query URL used to obtain that list. |
| `generate_dataset.py` | Download each L2 cube (public MSSL mirror), fit the 2-component Gaussian model with EISPAC, interpolate onto the SSI grid, mask bad fits, extract 15× 64×64 patches per raster, then partition patches train/val/test (80/10/10, by parent raster), simulate the tomographic measurements *on the 64×64 crops*, and compute `norm_stats.npy`. |

## Requirements & caveats

- **EISPAC** must be installed — it's pulled in by `pip install -e .` from the
  repo root (see `../setup.py`). `curl` or `wget` must be on `PATH` for downloads.
- **No credentials needed** — raw L2 cubes stream from the public MSSL mirror.
- **Heavy**: the run streams tens of GB of raw L2 data (each cube is deleted
  immediately after fitting, so peak disk stays modest) and the spectral fit is
  CPU-bound. Set `N_JOBS` in `generate_dataset.py` to your core count.
- **Not bit-identical**: the deterministic 80/10/10 split here will not exactly
  match the partition behind the published checkpoints. The canonical 100-patch
  evaluation set is therefore shipped separately and used directly for the
  reported results.

## Usage

```bash
# from the repo root
python build_dataset/generate_dataset.py
```

Outputs land under `../data/eis_build/` (`patches/`, then `dset/data/{train,val,test}/`
and `dset/norm_stats.npy`).
