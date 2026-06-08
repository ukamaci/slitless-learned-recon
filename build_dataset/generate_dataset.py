"""Build the EIS training dataset from scratch.

For each Hinode/EIS Active-Region raster in ``meta/file_names.txt`` (the result
of the Hinode SDC query recorded in ``meta/search_query.txt``), this script:

  1. downloads the calibrated L2 HDF5 cube from the public MSSL mirror,
  2. fits a two-component Gaussian + background model to the Fe XII 195.12 A
     window with EISPAC (primary line parameters = intensity, velocity, width),
  3. interpolates the corrected cube onto the SSI detector spectral grid,
  4. masks anomalous fits and extracts 15 random 64x64 patches per raster,
  5. re-fits intensity/velocity/width on each cropped, SSI-interpolated patch
     (rather than reusing the crop of the native-grid fit from step 2) so the
     ground truth is consistent with the cube the measurements get projected
     from in step 7 -- interpolation onto the SSI grid perturbs the spectrum
     enough that the native-grid fit is not the true best fit of that cube,
  6. saves one ``.npy`` dict per patch under ``<DATA_ROOT>/patches/``.

Once all rasters are processed, it then:

  7. partitions the patches into train/val/test (80/10/10) at the level of the
     *parent raster* (grouping by observation date) so no raster leaks across
     splits,
  8. simulates the multi-order tomographic measurements for each 64x64 patch
     (cheap at patch resolution -- this is why it happens after cropping rather
     than on the full raster),
  9. computes the dataset normalization statistics (``norm_stats.npy``) from
     the training split.

This is heavy: it streams ~64 GB of raw L2 data (deleted after each fit) and the
spectral fitting is CPU-bound. Run it on a multi-core machine. The raw downloads
require no credentials (public MSSL mirror).

The split is deterministic given ``SEED``. Note this will not bit-match the
exact partition used for the published models; the canonical 100-patch
evaluation set is shipped separately as ``data/eis_test_100.npz``.

Config is in the block below; edit ``DATA_ROOT`` / ``N_JOBS`` as needed.
"""
import os
import sys
import glob
import traceback
from collections import defaultdict

import numpy as np
from tqdm import tqdm
import matplotlib
matplotlib.use('Agg')
import eispac

# Make the repo root importable when run from anywhere.
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from ssrecon.forward import forward_op_tomo_3d
from ssrecon.eistools import (eis_to_ssi_interpolator, eis_random_cropper2,
                               fit_spectra_joblib, quickplot, download_eis)
from ssrecon.recon import mart_fit_spectra_joblib

# --- CONFIGURATION ---
HERE = os.path.dirname(os.path.abspath(__file__))
DATA_ROOT = os.path.join(REPO_ROOT, 'data', 'eis_build')   # where to build the dataset
L2_DIR = os.path.join(DATA_ROOT, 'l2')                      # transient raw L2 downloads
PATCH_DIR = os.path.join(DATA_ROOT, 'patches')             # per-patch .npy outputs (no meas yet)
FIG_DIR = os.path.join(DATA_ROOT, 'figs')                  # per-raster QC figures
OUT_DIR = os.path.join(DATA_ROOT, 'dset', 'data')          # output: train/val/test splits (with meas)
STATS_OUT_PATH = os.path.join(DATA_ROOT, 'dset', 'norm_stats.npy')
FILE_LIST = os.path.join(HERE, 'meta', 'file_names.txt')   # Hinode SDC scan list
TEMPLATE = os.path.join(REPO_ROOT, 'ssrecon', 'templates', 'fe_12_195_119.2c.template.h5')

WAVELENGTH = 195.119          # Angstroms (Fe XII line)
DISP_SCALE = 13.5 * 1.65 / 1000   # Angstroms per detector pixel
LAMDIM = 21                   # spectral bins on the SSI grid
N_JOBS = 48                   # parallel workers for the spectral fit
NUM_PATCHES = 15              # 64x64 patches extracted per raster
ORDERS = [0, -1, 1, -2, 2]    # spectral orders simulated by the forward operator

# Wavelength grid of the SSI-interpolated cube, used to re-fit param3d on the
# cropped patches (see generate_patches: the ground-truth fit must be redone on
# data_cube_i, not carried over from the native-grid fit, so that it stays
# consistent with the cube the measurements are projected from).
WAVE_SSI = WAVELENGTH + DISP_SCALE * (np.arange(LAMDIM) - LAMDIM // 2)

SPLIT_FRACS = (0.8, 0.1, 0.1)   # train / val / test
SEED = 0
LOG_EPS = 1.0   # must match the eps default in ssrecon/data_loader.py meas_transform/param_transform


def read_dates(file_list):
    """Parse EIS observation ``date_obs`` strings out of the Hinode SDC URL
    list (one ``.fits.gz`` download URL per line, e.g.
    ``.../eis_l0_20061201_050512.fits.gz``). The date string is the part of
    the filename after the ``eis_l0_`` prefix and before the extension, e.g.
    ``20061201_050512``.

    Args:
        file_list (str): Path to a text file with one SDC download URL per
            line (the format of ``meta/file_names.txt``).

    Returns:
        list[str]: Observation date strings ``<YYYYMMDD>_<HHMMSS>``, one per
        non-empty line, in file order.
    """
    with open(file_list) as f:
        return [line.split('/')[-1].split('.')[0][7:] for line in f.read().splitlines() if line.strip()]


def generate_patches():
    """Step 1 of the pipeline: build the flat pool of per-patch ``.npy``
    files under ``PATCH_DIR``.

    For every raster date in ``FILE_LIST`` (read via ``read_dates``), this
    downloads the calibrated L2 cube, fits the Fe XII 195.12 A line with
    EISPAC, interpolates the corrected cube onto the SSI detector spectral
    grid, masks anomalous fits, and extracts ``NUM_PATCHES`` random 64x64
    patches via ``eis_random_cropper2``. Each cropped patch is then re-fit
    on its own SSI-interpolated 64x64x21 sub-cube (via
    ``mart_fit_spectra_joblib`` on the ``WAVE_SSI`` grid) so the saved
    ground-truth ``int``/``vel``/``width`` is consistent with the cube the
    tomographic measurements will later be projected from in
    ``simulate_measurements`` -- interpolation onto the SSI grid perturbs the
    spectrum enough that the native-grid fit is not the true best fit of the
    interpolated cube. Measurements themselves are *not* simulated here: that
    (relatively expensive) step is deferred to ``simulate_measurements``,
    where it runs on the small 64x64 crops rather than the full-FOV cube.

    Rasters that fail (download error, fitting error, FOV smaller than 64x64,
    etc.) are skipped with a printed traceback; the loop continues with the
    next date.

    Args:
        None. All configuration is read from the module-level constants
        (``FILE_LIST``, ``L2_DIR``, ``PATCH_DIR``, ``FIG_DIR``, ``TEMPLATE``,
        ``WAVELENGTH``, ``DISP_SCALE``, ``LAMDIM``, ``N_JOBS``,
        ``NUM_PATCHES``, ``WAVE_SSI``).

    Returns:
        None. Side effects only: writes one ``data_<date>_<i>.npy`` dict
        (keys ``int``, ``vel``, ``width``, ``datacube``, ``filename``,
        ``patch_coords`` -- no ``meas_*`` yet) per patch to ``PATCH_DIR``,
        and one per-raster QC figure ``<date>.png`` to ``FIG_DIR``.
    """
    for d in (L2_DIR, PATCH_DIR, FIG_DIR):
        os.makedirs(d, exist_ok=True)

    dates = read_dates(FILE_LIST)
    print(f"{len(dates)} candidate rasters from {FILE_LIST}")

    for num, date in enumerate(tqdm(dates)):
        try:
            print(f'{num + 1}/{len(dates)}: {date}')
            download_eis(date, L2_DIR + os.sep)

            eis_filepath = os.path.join(L2_DIR, f'eis_{date}.data.h5')
            data_cube = eispac.read_cube(eis_filepath, window=WAVELENGTH)
            tmplt = eispac.read_template(TEMPLATE)

            if min(data_cube.data.shape[:2]) < 64:
                print(f'{date} FOV {data_cube.data.shape[:2]} too small (<64), skipping')
                continue

            # raw L2 no longer needed once read into memory
            os.remove(eis_filepath)
            os.remove(os.path.join(L2_DIR, f'eis_{date}.head.h5'))

            print(f"Fitting spectra for {date} (joblib, {N_JOBS} workers)...")
            param3d, err3d, status2d, cube_cor = fit_spectra_joblib(
                data_cube, tmplt, n_jobs=N_JOBS, component=0)

            # Interpolate corrected cube onto SSI detector grid.
            data_cube_i = eis_to_ssi_interpolator(cube_cor, data_cube.wavelength, lamdim=LAMDIM)
            data_cube_i *= DISP_SCALE

            # Mask anomalous fits (paper Section: Dataset masking protocol).
            val_mask = (
                (param3d[0] < 100.0) |
                (param3d[0] > 8000.0) |
                (np.abs(param3d[1]) > 68.5) |
                (param3d[2] < 0.022)
            )
            mask = val_mask | (err3d[0] == 0)

            # param3d_c (the native-grid-fit crop) is discarded below: it is
            # re-fit from data_cube_i, the cube the measurements are actually
            # projected from (see refit note above WAVE_SSI).
            _, dc_c, patch_coords = eis_random_cropper2(
                param3d=param3d, data_cube=data_cube_i,
                mask=mask, numcopies=NUM_PATCHES, patchsize=(64, 64))

            fig, ax = quickplot(array=param3d, patch_coords=patch_coords,
                                patchsize=(64, 64), title=f'{date} Full')
            fig.savefig(os.path.join(FIG_DIR, f'{date}.png'))

            for i in range(len(dc_c)):
                # Re-fit on the cropped, SSI-interpolated cube so that the
                # ground-truth int/vel/width is consistent with the
                # measurements that will later be projected from this same
                # cube (forward_op_tomo_3d sees data_cube_i, not data_cube).
                param3d_patch = mart_fit_spectra_joblib(
                    dc_c[i].transpose(2, 0, 1), tmplt, WAVE_SSI, n_jobs=N_JOBS, component=0)
                out = {
                    'int': param3d_patch[0], 'vel': param3d_patch[1],
                    'width': param3d_patch[2], 'datacube': dc_c[i],
                    'filename': f'{date}', 'patch_coords': patch_coords[i],
                }
                np.save(os.path.join(PATCH_DIR, f'data_{date}_{i}.npy'), out)
        except Exception:
            traceback.print_exc()
            continue


def partition_by_raster():
    """Step 2 of the pipeline: assign every patch in ``PATCH_DIR`` to a
    train/val/test split at the level of its *parent raster*.

    Patch filenames encode their parent raster as ``data_<date>_<i>.npy``
    where ``<date>`` is ``<YYYYMMDD>_<HHMMSS>``; patches are grouped by that
    date, the unique raster dates are shuffled with a ``SEED``-seeded RNG,
    and the first ``SPLIT_FRACS[0]``/``SPLIT_FRACS[1]``/remainder fractions of
    rasters (by count, not patch count) are assigned to train/val/test. This
    guarantees no single raster contributes patches to more than one split
    (preventing leakage between near-identical neighboring crops). The
    ``OUT_DIR/{train,val,test}`` directories are created if missing.

    Args:
        None. Reads ``PATCH_DIR``, ``OUT_DIR``, ``SPLIT_FRACS``, and ``SEED``
        from the module-level configuration.

    Returns:
        tuple[dict[str, list[str]], dict[str, str]]:
            ``by_raster`` -- maps each raster date string to the list of
            patch file paths belonging to it.
            ``split_of`` -- maps each raster date string to its assigned
            split name (``'train'``, ``'val'``, or ``'test'``).

    Raises:
        FileNotFoundError: If no ``data_*.npy`` patches are found in
            ``PATCH_DIR`` (i.e. ``generate_patches`` has not been run yet).
    """
    files = sorted(glob.glob(os.path.join(PATCH_DIR, 'data_*.npy')))
    if not files:
        raise FileNotFoundError(f"No patches in {PATCH_DIR}; run generate_patches() first.")

    by_raster = defaultdict(list)
    for f in files:
        date = '_'.join(os.path.basename(f).split('_')[1:3])  # <YYYYMMDD>_<HHMMSS>
        by_raster[date].append(f)

    rasters = sorted(by_raster)
    rng = np.random.default_rng(SEED)
    rng.shuffle(rasters)
    n = len(rasters)
    n_tr = int(SPLIT_FRACS[0] * n)
    n_va = int(SPLIT_FRACS[1] * n)
    split_of = {}
    for r in rasters[:n_tr]:
        split_of[r] = 'train'
    for r in rasters[n_tr:n_tr + n_va]:
        split_of[r] = 'val'
    for r in rasters[n_tr + n_va:]:
        split_of[r] = 'test'

    for split in ('train', 'val', 'test'):
        os.makedirs(os.path.join(OUT_DIR, split), exist_ok=True)

    print(f"{n} rasters -> {n_tr} train / {n_va} val / {n - n_tr - n_va} test")
    return by_raster, split_of


def simulate_measurements(by_raster, split_of):
    """Step 3 of the pipeline: simulate the multi-order tomographic
    measurements for every patch and write the completed dicts into their
    assigned split directories under ``OUT_DIR``.

    For each patch file (grouped by raster via ``by_raster``, routed to a
    split via ``split_of``), this loads the ``.npy`` dict produced by
    ``generate_patches``, runs ``forward_op_tomo_3d`` on its 64x64x21
    ``datacube`` for the spectral orders in ``ORDERS``, adds the resulting
    ``meas_0``/``meas_-1``/``meas_1``/``meas_-2``/``meas_2`` arrays to the
    dict, and re-saves it (under the same filename) into
    ``OUT_DIR/<split>/``. Running the forward model on the small 64x64 crop
    rather than the full-FOV cube is what makes this step cheap enough to
    defer until after partitioning/cropping.

    Args:
        by_raster (dict[str, list[str]]): Maps raster date strings to lists
            of patch file paths, as returned by ``partition_by_raster``.
        split_of (dict[str, str]): Maps raster date strings to split names
            (``'train'``/``'val'``/``'test'``), as returned by
            ``partition_by_raster``.

    Returns:
        None. Side effect only: writes one completed ``.npy`` patch dict
        (now including ``meas_*`` keys) per input patch into
        ``OUT_DIR/<split>/``.
    """
    print("\nSimulating tomographic measurements...")
    for date, files in tqdm(by_raster.items()):
        split = split_of[date]
        for f in files:
            data = np.load(f, allow_pickle=True).item()
            cube = data['datacube']
            meas = forward_op_tomo_3d(cube.transpose(2, 0, 1), orders=ORDERS)
            data['meas_0'], data['meas_-1'], data['meas_1'], data['meas_-2'], data['meas_2'] = meas
            np.save(os.path.join(OUT_DIR, split, os.path.basename(f)), data)


def compute_norm_stats():
    """Step 4 of the pipeline: compute and save dataset normalization
    statistics from the training split alone (never from val/test, to avoid
    leaking their distribution into the normalization the network is trained
    under).

    Loads every ``.npy`` patch dict in ``OUT_DIR/train/`` (which by this
    point must already contain ``meas_*`` keys -- i.e. ``simulate_measurements``
    must have run first), stacks the ``int``/``vel``/``width``/``meas_0``
    arrays across the whole split, and computes both linear and log-domain
    (``log(x + LOG_EPS)``) means/stds/extrema. The resulting key set matches
    the schema expected by ``ssrecon.data_loader.meas_transform`` /
    ``param_transform`` (log-zscore for intensity/measurements, zscore for
    velocity/width) and the shipped ``models/norm_stats.npy``.

    Args:
        None. Reads ``OUT_DIR``, ``STATS_OUT_PATH``, and ``LOG_EPS`` from the
        module-level configuration.

    Returns:
        None. Side effects only: writes the ``stats`` dict (keys
        ``int_max``, ``int_mean``, ``int_min``, ``int_log_mean``,
        ``int_log_std``, ``meas_mean``, ``meas_min``, ``meas_log_mean``,
        ``meas_log_std``, ``vel_mean``, ``vel_std``, ``width_mean``,
        ``width_std``, ``log_eps``) to ``STATS_OUT_PATH`` via
        ``np.save``, and prints each key/value pair.
    """
    print("\nComputing norm_stats.npy from the training split...")
    train_files = glob.glob(os.path.join(OUT_DIR, 'train', '*.npy'))
    int_list, vel_list, wid_list, meas_list = [], [], [], []
    for f in tqdm(train_files):
        d = np.load(f, allow_pickle=True).item()
        int_list.append(d['int']); vel_list.append(d['vel'])
        wid_list.append(d['width']); meas_list.append(d['meas_0'])
    int_arr, vel_arr = np.stack(int_list), np.stack(vel_list)
    wid_arr, meas_arr = np.stack(wid_list), np.stack(meas_list)
    log_int, log_meas = np.log(int_arr + LOG_EPS), np.log(meas_arr + LOG_EPS)
    # Key set matches the shipped models/norm_stats.npy schema exactly; the
    # published U-Nets use the log-zscore (intensity/meas) + zscore (vel/width).
    stats = {
        'int_max': np.max(int_arr),
        'int_mean': np.mean(int_arr),
        'meas_mean': np.mean(meas_arr),
        'vel_mean': np.mean(vel_arr),
        'vel_std': np.std(vel_arr),
        'width_mean': np.mean(wid_arr),
        'width_std': np.std(wid_arr),
        'int_log_mean': np.mean(log_int),
        'int_log_std': np.std(log_int),
        'meas_log_mean': np.mean(log_meas),
        'meas_log_std': np.std(log_meas),
        'int_min': np.min(int_arr),
        'meas_min': np.min(meas_arr),
        'log_eps': LOG_EPS,
    }
    np.save(STATS_OUT_PATH, stats)
    print(f"Saved stats to {STATS_OUT_PATH}")
    for k, v in stats.items():
        print(f"  {k}: {v}")


def main():
    """Run the full dataset-build pipeline end to end: extract and re-fit
    patches (``generate_patches``), partition them by parent raster
    (``partition_by_raster``), simulate their tomographic measurements
    (``simulate_measurements``), and compute normalization statistics from
    the training split (``compute_norm_stats``).

    Args:
        None.

    Returns:
        None. Side effects only -- see the docstrings of the four pipeline
        steps for what gets written to disk and where.
    """
    generate_patches()
    by_raster, split_of = partition_by_raster()
    simulate_measurements(by_raster, split_of)
    compute_norm_stats()


if __name__ == '__main__':
    main()
