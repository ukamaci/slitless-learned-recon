"""Reproduce the comparison experiments (Tables 1 & 2, and the per-config figures)
from the paper "Solar Slitless Spectroscopy with Learned Reconstruction".

Evaluates one of the three methods --- the proposed U-Net, MART, or 1D MAP ---
on the 100-patch held-out EIS test set across the seven (K, gamma) configurations:

    K in {2,3,4,5} at native SNR (gamma = inf)   -> Table 1
    gamma in {10,20,30} at K = 3                  -> Table 2

For the U-Net this loads the trained checkpoints shipped in ``models/``; for MART
and 1D MAP it runs the iterative classical solvers (slow: hours for the full sweep).

Usage:
    python reproduce/run_comparison.py --method unet
    python reproduce/run_comparison.py --method mart
    python reproduce/run_comparison.py --method 1dmap

Outputs (summary tables, per-patch figures, pickles) are written under
``reproduce/outputs/<timestamp>_<METHOD>/``.
"""
import os
import sys
import argparse
import datetime
import pickle
import time
import numpy as np
import matplotlib
matplotlib.use('Agg')  # headless: we only save figures
import matplotlib.pyplot as plt

# Make the repo root importable when run from anywhere.
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from ssrecon.forward import Imager
from ssrecon.recon import (
    map1d, mart_twostage, nn_solver, Reconstructor_Multi,
)

# ==============================================================================
# 1. CONFIGURATION
# ==============================================================================
# The 7 evaluated configurations: (K, dbsnr). dbsnr=None means noiseless (gamma=inf).
CONFIGS = [
    (2, None), (3, None), (4, None), (5, None),
    (3, 10), (3, 20), (3, 30),
]

DATA_FILE = os.path.join(REPO_ROOT, 'data', 'eis_test_100.npz')

# Patch index 45 is an extreme active-region intensity outlier (true peak well
# above the bulk distribution); it is excluded from all reported tables, figures,
# and metrics. Downstream figures derive from the Rec.pickle written here, so the
# exclusion propagates automatically.
EXCLUDE_IDX = [45]

# ==============================================================================
# 2. METHOD-SPECIFIC HYPERPARAMETERS
# ==============================================================================
# 1D MAP regularization weights, tuned per (K, dbsnr) on the EIS training set.
OPTIMAL_PARAMS_1DMAP = {
    (2, None): {'lam_v': 7.1e4, 'lam_w': 1.3e5},
    (3, None): {'lam_v': 5.1e5, 'lam_w': 1.0e6},
    (4, None): {'lam_v': 7.3e5, 'lam_w': 1.5e6},
    (5, None): {'lam_v': 1.1e6, 'lam_w': 2.4e6},
    (3, 10):   {'lam_v': 1.2e7, 'lam_w': 2.6e8},
    (3, 20):   {'lam_v': 1.2e7, 'lam_w': 3.7e7},
    (3, 30):   {'lam_v': 5.9e6, 'lam_w': 7.2e6},
}

# MART (mart_twostage) structural / spectral-prior parameters.
MART_PRIOR_PARAMS = {
    'fitter': 'mpfit',
    'psi': 0.2,
    'prior_weight': 1.0,
    'maxouter': 5,
    'maxinner': 20,
    'frac1': 0.8555,
    'frac2': 0.0521,
    'frac_bg': 0.0924,
    'cent1': -1.13 * (195.11794 / 299792.458) + 195.11803,
    'wid1': 42.74 * (195.11794 / 299792.458),
    'cent2': 195.17803,
    'wid2': 42.74 * (195.11794 / 299792.458),
    'bg_shape_norm': [0.04762] * 21,
}

# U-Net checkpoints (folder names under models/), one per (K, dbsnr).
UNET_MODEL_PATHS = {
    (2, None): 'unet_K2_noiseless',
    (3, None): 'unet_K3_noiseless',
    (4, None): 'unet_K4_noiseless',
    (5, None): 'unet_K5_noiseless',
    (3, 10):   'unet_K3_snr10',
    (3, 20):   'unet_K3_snr20',
    (3, 30):   'unet_K3_snr30',
}


# ==============================================================================
# 3. RUNNER
# ==============================================================================
def run_all_configs(method, seed=None, save_figures=False):
    """Run one reconstruction method (U-Net, MART, or 1D MAP) across all 7
    benchmark ``(K, dbsnr)`` sweep configurations on the 100-patch
    held-out EIS test set, save per-configuration results/figures/pickles,
    and write the final summary tables reproducing the paper's Tables 1
    and 2.

    Loads the held-out test dataset from ``DATA_FILE`` (preferring the
    ``'meas_damped'`` array if present, else ``'meas'``), drops the
    excluded outlier patch indices (``EXCLUDE_IDX``), and creates a
    timestamped output directory ``reproduce/outputs/<timestamp>_<METHOD>/``.
    For each of the 7 ``CONFIGS`` entries ``(K, dbsnr)`` -- in order, the
    4 native-SNR configs varying the number of projections ``K`` (Table 1)
    followed by the 3 fixed-``K=3`` configs varying the Poisson SNR
    ``dbsnr`` (Table 2) -- it: builds an ``Imager`` with the appropriate
    spectral-order subset and noise model (``noise_model='poisson'`` with
    ``avg_count = dbsnr**2`` when ``dbsnr`` is not ``None``, else
    noiseless); selects the solver and its method-specific keyword
    arguments (``map1d``/``OPTIMAL_PARAMS_1DMAP`` for ``'1dmap'``,
    ``mart_twostage``/``MART_PRIOR_PARAMS`` for ``'mart'``,
    ``nn_solver``/``UNET_MODEL_PATHS`` for ``'unet'``); runs a
    ``Reconstructor_Multi`` over all retained patches with a single noise
    realization; accumulates the mean physical-unit RMSE/bias into
    ``results_summary``; prints progress, per-channel error metrics, and
    an elapsed/ETA estimate; and writes a per-configuration subdirectory
    containing a ``summary.txt`` (solver parameters and aggregate metrics),
    optional per-patch comparison PNGs (when ``save_figures`` is True, via
    each reconstruction's ``.plot(compare=True, ...)``), and a
    ``Rec.pickle`` (the full pickled ``Reconstructor_Multi``, consumed
    downstream by ``make_figures.py``). After the sweep, delegates to
    ``_write_tables`` to print and save the final summary tables and the
    aggregate ``results_summary.pickle``.

    Args:
        method (str): Which reconstruction method to evaluate -- one of
            ``'unet'`` (loads pretrained U-Net checkpoints via
            ``nn_solver``), ``'mart'`` (runs the iterative
            ``mart_twostage`` MART solver), or ``'1dmap'`` (runs the
            iterative ``map1d`` per-column MAP solver). Determines both
            the solver function and which hyperparameter dict
            (``UNET_MODEL_PATHS``, ``MART_PRIOR_PARAMS``, or
            ``OPTIMAL_PARAMS_1DMAP``) supplies its keyword arguments.
        seed (int, optional): If given, seeds ``numpy.random`` before the
            sweep begins, making the Poisson-noise draws in the noisy
            (``dbsnr in {10, 20, 30}``) configurations exactly
            reproducible across runs. Defaults to ``None`` (no seeding).
        save_figures (bool): If True, additionally renders and saves a
            per-patch ground-truth-vs-reconstruction comparison PNG
            (``recon_<i>.png``) for every patch in every configuration via
            ``Rec.recons[i].plot(compare=True, ...)``. This is slow and
            not required for the summary tables -- it is only needed if
            one wants per-patch figures beyond what ``make_figures.py``
            derives from ``Rec.pickle``. Defaults to False.

    Returns:
        None: Writes all results (summary tables, per-config summaries,
        optional figures, and pickled ``Reconstructor_Multi`` objects) to
        disk under ``reproduce/outputs/<timestamp>_<METHOD>/`` and prints
        progress/summary information; does not return a value.

    Raises:
        ValueError: If ``method`` is not one of ``'1dmap'``, ``'mart'``,
            or ``'unet'``.
    """
    if seed is not None:
        np.random.seed(seed)

    print(f"Loading dataset: {DATA_FILE} ...")
    data = np.load(DATA_FILE)
    meas_key = 'meas_damped' if 'meas_damped' in data.files else 'meas'

    # Keep all patches except the excluded outlier(s).
    n_total = data['param3d'].shape[0]
    keep = np.array([i for i in range(n_total) if i not in EXCLUDE_IDX])
    if len(keep) < n_total:
        print(f"Excluding patch index(es) {EXCLUDE_IDX}: "
              f"{n_total} -> {len(keep)} patches")
    param4dar = data['param3d'][keep]
    all_meas = data[meas_key][keep]

    now = datetime.datetime.now().strftime('%Y_%m_%d__%H_%M_%S')
    master_savedir = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), 'outputs',
        f'{now}_{method.upper()}')
    os.makedirs(master_savedir, exist_ok=True)
    print(f"\nResults will be saved to:\n  -> {master_savedir}/\n")

    results_summary = {}
    total_configs = len(CONFIGS)
    global_start_time = time.time()

    for idx, (K, dbsnr) in enumerate(CONFIGS):
        snr_str = f"{dbsnr} dB" if dbsnr is not None else "Noiseless"
        print("\n" + "=" * 70)
        print(f" CONFIG {idx + 1}/{total_configs}: K={K}, SNR={snr_str}")
        print("=" * 70)

        spectral_orders = [0, -1, 1, -2, 2][:K]
        meas4dar = all_meas[:, :K]
        noise_model = 'poisson' if dbsnr is not None else None
        avg_count = dbsnr ** 2 if dbsnr is not None else None

        Imgr = Imager(
            pixelated=True,
            spectral_orders=spectral_orders,
            dispersion_scale=0.022275,
            mid_wavelength=195.119,
            dbsnr=dbsnr,
            noise_model=noise_model,
            avg_count=avg_count,
        )

        # Solver-specific arguments
        if method == '1dmap':
            solver = map1d
            kwargs = {'OPTIMIZER': 'L-BFGS-B', 'DATA_FIDELITY': 'L2',
                      'lam_i': 1e-4, 'maxiter': 10000}
            kwargs.update(OPTIMAL_PARAMS_1DMAP[(K, dbsnr)])
        elif method == 'mart':
            solver = mart_twostage
            kwargs = MART_PRIOR_PARAMS.copy()
        elif method == 'unet':
            solver = nn_solver
            kwargs = {'model_path': UNET_MODEL_PATHS[(K, dbsnr)]}
        else:
            raise ValueError("method must be '1dmap', 'mart', or 'unet'.")

        Rec = Reconstructor_Multi(
            imager=Imgr,
            param4dar=param4dar,
            meas4dar=meas4dar,
            pix=False,            # ground-truth source is in physical units
            solver=solver,
            intenscaling=False,
            **kwargs,
        )

        print(f"Running {method.upper()} over {len(param4dar)} patches...")
        Rec.solve(num_realizations=1)

        rmse_phy = Rec.rmse_phy.mean(axis=(0, 1))
        bias_phy = Rec.bias_phy.mean(axis=(0, 1))
        results_summary[(K, dbsnr)] = {
            'rmse': rmse_phy, 'bias': bias_phy, 'time': Rec.times.mean()}

        print(f"  Int RMSE: {rmse_phy[0]:.2f} | Bias: {bias_phy[0]:.2f}")
        print(f"  Vel RMSE: {rmse_phy[1]:.3f} | Bias: {bias_phy[1]:.3f}")
        print(f"  Wid RMSE: {rmse_phy[2]:.3f} | Bias: {bias_phy[2]:.3f}")

        elapsed = time.time() - global_start_time
        eta = elapsed / (idx + 1) * (total_configs - (idx + 1))
        print(f"\n  -> [Elapsed: {datetime.timedelta(seconds=int(elapsed))} | "
              f"ETA: {datetime.timedelta(seconds=int(eta))}]")

        # ---- per-config saving ----
        config_name = f'K_{K}_{noise_model}_dbsnr_{dbsnr}'
        savedir = os.path.join(master_savedir, config_name)
        os.makedirs(savedir, exist_ok=True)

        recon_summary = [
            '############## Recon Parameters ############## \n',
            f'Solver: {Rec.solver.__name__} \n',
            f'Num Detectors: {K} \n',
            f'Noise Model / dbsnr: {noise_model} / {dbsnr} \n',
            f'Num Realizations: {Rec.num_realizations} \n',
            f'Solver Params: {Rec.solver_params} \n',
            f'Recon Time Avg: {Rec.times.mean():.2f} s \n',
            f'RMSE_phy Avg: {Rec.rmse_phy.mean(axis=(0, 1))} \n',
            f'MAE_phy Avg: {Rec.mae_phy.mean(axis=(0, 1))} \n',
            f'Bias_phy Avg: {Rec.bias_phy.mean(axis=(0, 1))} \n',
        ]
        with open(os.path.join(savedir, 'summary.txt'), 'w') as fh:
            fh.writelines(recon_summary)

        # Per-patch comparison figures (optional; not needed for the tables).
        if save_figures:
            recons = Rec.recons
            print(f"  Saving {len(recons)} comparison figures...")
            for i in range(len(recons)):
                fig, ax = recons[i].plot(compare=True, title=f'{Rec.solver.__name__}')
                fig.savefig(os.path.join(savedir, f'recon_{i}.png'))
                plt.close(fig)

        with open(os.path.join(savedir, 'Rec.pickle'), 'wb') as fh:
            pickle.dump(Rec, fh)

    _write_tables(method, results_summary, CONFIGS, master_savedir)
    total = time.time() - global_start_time
    print(f"\nDone in {datetime.timedelta(seconds=int(total))}. "
          f"Outputs in {master_savedir}/")


def _summary_row(label, rmse, bias):
    """Format a single fixed-width summary-table row showing one
    configuration's per-channel (intensity, velocity, line width)
    physical-unit RMSE and bias values, aligned to match ``_write_tables``'
    column header.

    Args:
        label (str): Row label identifying the configuration (e.g.
            ``'K=3'`` or ``'10dB'``/``'inf'``), right-justified to 8
            characters.
        rmse (Sequence[float]): Length-3 sequence of per-channel RMSE
            values ``(intensity, velocity, line width)``, formatted with
            1 decimal place for intensity and 3 for velocity/width.
        bias (Sequence[float]): Length-3 sequence of per-channel bias
            values ``(intensity, velocity, line width)``, formatted
            analogously to ``rmse``.

    Returns:
        str: A single formatted summary-table row string of the form
        ``"{label:>8} | {int_rmse:8.1f} {int_bias:8.1f} | {vel_rmse:8.3f}
        {vel_bias:8.3f} | {wid_rmse:8.3f} {wid_bias:8.3f}"``.
    """
    return (f"{label:>8} | {rmse[0]:8.1f} {bias[0]:8.1f} | "
            f"{rmse[1]:8.3f} {bias[1]:8.3f} | {rmse[2]:8.3f} {bias[2]:8.3f}")


def _write_tables(method, results_summary, configs, master_savedir):
    """Build, print, and persist the final summary tables (reproducing the
    paper's Tables 1 and 2) and the aggregate results-summary pickle from
    the per-configuration RMSE/bias results accumulated by
    ``run_all_configs``.

    Constructs a shared fixed-width column header (``config | int rmse
    int bias | vel rmse vel bias | wid rmse wid bias``), then assembles
    two tables as lists of formatted rows (via ``_summary_row``): "Table
    1" iterating ``K in [2, 3, 4, 5]`` at native SNR (``dbsnr=None``,
    skipping any missing entries), and "Table 2" iterating
    ``snr in [10, 20, 30, None]`` at fixed ``K=3`` (labeling the
    noiseless entry ``'inf'`` and others ``'<snr>dB'``, again skipping
    missing entries). Prints both tables to stdout under a banner
    identifying the method, writes their concatenated text to
    ``summary_tables.txt``, and pickles the raw ``results_summary`` dict
    to ``results_summary.pickle`` (the file consumed by
    ``make_figures.py``'s ``figure_bar_charts``) -- both inside
    ``master_savedir``.

    Args:
        method (str): The method name (``'unet'``, ``'mart'``, or
            ``'1dmap'``) used to label the printed banner and table
            headers (uppercased).
        results_summary (dict): Mapping from ``(K, dbsnr)`` configuration
            tuples to per-configuration result dicts holding at least
            ``'rmse'`` and ``'bias'`` (length-3 per-channel sequences),
            as accumulated by ``run_all_configs``. Pickled verbatim to
            ``results_summary.pickle``.
        configs (list[tuple]): The list of ``(K, dbsnr)`` configuration
            tuples that were swept (``CONFIGS``). Accepted for interface
            documentation/consistency but not directly iterated --
            ``_write_tables`` instead iterates the fixed table-defining
            sequences ``[2, 3, 4, 5]`` and ``[10, 20, 30, None]`` and
            looks up matching entries in ``results_summary``.
        master_savedir (str): Path to the run's master output directory
            (``reproduce/outputs/<timestamp>_<METHOD>/``) where
            ``summary_tables.txt`` and ``results_summary.pickle`` are
            written.

    Returns:
        None: Prints the summary tables to stdout and writes
        ``summary_tables.txt``/``results_summary.pickle`` to
        ``master_savedir``; does not return a value.
    """
    header = (f"{'config':>8} | {'int rmse':>8} {'int bias':>8} | "
              f"{'vel rmse':>8} {'vel bias':>8} | {'wid rmse':>8} {'wid bias':>8}")
    sep = "-" * len(header)

    lines = [f"--- Table 1: varying K at native SNR ({method.upper()}) ---", header, sep]
    for K in [2, 3, 4, 5]:
        res = results_summary.get((K, None))
        if res:
            lines.append(_summary_row(f"K={K}", res['rmse'], res['bias']))
    lines += ["", f"--- Table 2: varying SNR at K=3 ({method.upper()}) ---", header, sep]
    for snr in [10, 20, 30, None]:
        res = results_summary.get((3, snr))
        if res:
            label = "inf" if snr is None else f"{snr}dB"
            lines.append(_summary_row(label, res['rmse'], res['bias']))

    print("\n\n" + "=" * 80)
    print(f" SUMMARY TABLES FOR {method.upper()} (compare against the paper's Tables 1-2) ")
    print("=" * 80)
    print("\n".join(lines))

    with open(os.path.join(master_savedir, 'summary_tables.txt'), 'w') as fh:
        fh.write("\n".join(lines) + "\n")
    with open(os.path.join(master_savedir, 'results_summary.pickle'), 'wb') as fh:
        pickle.dump(results_summary, fh)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method', choices=['unet', 'mart', '1dmap'],
                        default='unet', help='reconstruction method to evaluate')
    parser.add_argument('--seed', type=int, default=None,
                        help='optional RNG seed for the Poisson noise draws in the '
                             'noisy (gamma=10/20/30) configs, for exact reproducibility')
    parser.add_argument('--save-figures', action='store_true',
                        help='also save per-patch comparison PNGs (slow; not needed '
                             'for the tables, and required only by make_figures.py via Rec.pickle)')
    args = parser.parse_args()
    run_all_configs(args.method, seed=args.seed, save_figures=args.save_figures)
