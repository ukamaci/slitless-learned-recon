"""Regenerate the main comparison figures from the paper
"Solar Slitless Spectroscopy with Learned Reconstruction".

It consumes the outputs produced by ``run_comparison.py`` for all three methods
(U-Net, MART, 1D MAP) and produces:

    recons_final.png   - qualitative ground-truth vs. reconstruction maps (Fig. comps)
    joint_scatter.png  - hexbin estimated-vs-true with Pearson r (Fig. scatter)
    bar_charts.png     - RMSE/bias sweep over K and gamma (Fig. compsweep)

Run the three methods first, e.g.:
    python reproduce/run_comparison.py --method unet
    python reproduce/run_comparison.py --method mart
    python reproduce/run_comparison.py --method 1dmap

then point this script at the three output directories:
    python reproduce/make_figures.py \
        --unet-dir  reproduce/outputs/<...>_UNET \
        --mart-dir  reproduce/outputs/<...>_MART \
        --1dmap-dir reproduce/outputs/<...>_1DMAP
"""
import os
import sys
import argparse
import pickle
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

SPEED_OF_LIGHT = 299792.458  # km/s

# Optional prettier style; degrade gracefully if scienceplots is absent.
try:
    import scienceplots  # noqa: F401
    plt.style.use(['science', 'no-latex'])
except Exception:
    pass


def _config_folder(config):
    """Translate a sweep-configuration key string into the corresponding
    on-disk per-configuration output folder name produced by
    ``run_comparison.py``.

    Parses a ``'K_<K>_dbsnr_<dbsnr>'`` key (e.g. ``'K_3_dbsnr_None'`` for a
    noiseless run with 3 projections, or ``'K_3_dbsnr_10'`` for a Poisson-
    noise run at SNR 10) into its ``K`` and ``dbsnr`` components, and
    reassembles them into the directory-naming convention used by
    ``run_comparison.py`` -- which additionally encodes whether noise was
    applied (``'None'`` for noiseless runs, ``'poisson'`` for any numeric
    ``dbsnr``) as a middle segment.

    Args:
        config (str): A sweep-configuration key of the form
            ``'K_<K>_dbsnr_<dbsnr>'``, where ``<K>`` is the number of
            projections (e.g. ``'3'``) and ``<dbsnr>`` is either ``'None'``
            (noiseless) or a numeric SNR string (e.g. ``'10'``).

    Returns:
        str: The on-disk folder name
        ``f'K_{K_str}_{noise_seg}_dbsnr_{dbsnr_str}'``, where
        ``noise_seg`` is ``'None'`` for noiseless configs or ``'poisson'``
        for noisy configs (e.g. ``'K_3_None_dbsnr_None'`` or
        ``'K_3_poisson_dbsnr_10'``).
    """
    K_str = config[2:config.index('_dbsnr_')]
    dbsnr_str = config[config.index('_dbsnr_') + 7:]
    noise_seg = 'None' if dbsnr_str == 'None' else 'poisson'
    return f'K_{K_str}_{noise_seg}_dbsnr_{dbsnr_str}'


def _load_rec(method_dir, config):
    """Load a pickled ``Recon``/``Reconstructor``-like results object for a
    given comparison method and sweep configuration.

    Resolves the on-disk path as
    ``<method_dir>/<config-folder>/Rec.pickle`` (using ``_config_folder``
    to translate the ``config`` key into the matching per-configuration
    subdirectory name produced by ``run_comparison.py``) and unpickles it.

    Args:
        method_dir (str): Path to a single method's ``run_comparison.py``
            output directory (e.g. the U-Net, MART, or 1D-MAP results
            root, as supplied via ``--unet-dir``/``--mart-dir``/
            ``--1dmap-dir``).
        config (str): A sweep-configuration key of the form
            ``'K_<K>_dbsnr_<dbsnr>'`` (see ``_config_folder``) selecting
            which per-configuration subdirectory's ``Rec.pickle`` to load.

    Returns:
        Any: The unpickled results object stored in ``Rec.pickle`` --
        in this codebase, an object exposing ``.sources`` (ground-truth
        ``Source`` instances), ``.recons`` (per-source reconstruction
        results with a ``.recon`` parameter-map array), and ``.imager``
        (the ``Imager`` used for unit conversion via ``frompix``).
    """
    path = os.path.join(method_dir, _config_folder(config), 'Rec.pickle')
    with open(path, 'rb') as f:
        return pickle.load(f)


# ---------------------------------------------------------------------------
def figure_recons_final(dirs, outpath, config='K_3_dbsnr_None', idx_im=13):
    """Generate and save the qualitative ground-truth-vs-reconstruction
    comparison figure ("Fig. comps" in the paper): a 3-row x 4-column grid
    of intensity/velocity/line-width maps for the ground truth and each of
    the three compared methods (U-Net, MART, 1D MAP), for one selected
    validation patch.

    Loads each method's pickled results object for the requested sweep
    ``config`` (via ``_load_rec``), selects the patch at index ``idx_im``,
    converts both the ground-truth parameter maps and each method's
    pixel-unit reconstruction into shared physical units (intensity in
    erg cm⁻² s⁻¹ sr⁻¹, velocity and line width in km/s -- the line width
    of the ground truth is converted from its native wavelength units via
    ``true[2] * SPEED_OF_LIGHT / rest_wl``, while reconstructions are
    converted via the nested ``to_phys`` helper using each method's own
    ``imager.frompix``), and renders a 3x4 ``imshow`` grid (rows =
    intensity/velocity/line-width with per-row, ground-truth-derived
    colorbar limits and colormaps ``['hot', 'seismic', 'plasma']``;
    columns = ``['Ground Truth', 'U-Net', 'MART', '1D MAP']``) which is
    saved to ``outpath`` at 300 DPI.

    Args:
        dirs (dict[str, str]): Mapping from method key (``'unet'``,
            ``'mart'``, ``'1dmap'``) to that method's ``run_comparison.py``
            output directory, forwarded to ``_load_rec``.
        outpath (str): Filesystem path (including filename) where the
            rendered figure PNG is saved via ``fig.savefig``.
        config (str): Sweep-configuration key (e.g. ``'K_3_dbsnr_None'``)
            selecting which per-configuration ``Rec.pickle`` to load for
            each method, forwarded to ``_load_rec``. Defaults to
            ``'K_3_dbsnr_None'`` (3 projections, noiseless).
        idx_im (int): Index into ``Rec.sources``/``Rec.recons`` selecting
            which validation patch's ground truth and reconstructions to
            display. Defaults to 13.

    Returns:
        None: Saves the figure to ``outpath``, closes it, and prints a
        confirmation message; does not return a value.
    """
    Rec_unet = _load_rec(dirs['unet'], config)
    Rec_mart = _load_rec(dirs['mart'], config)
    Rec_map1d = _load_rec(dirs['1dmap'], config)

    def to_phys(Rec):
        """Convert a loaded results object's selected-patch reconstruction
        (``Rec.recons[idx_im].recon[0]``, in pixel units) into physical
        units via that method's own ``imager.frompix``, with line width
        expressed in km/s.

        Args:
            Rec (Any): A loaded per-method results object (as returned by
                ``_load_rec``), exposing ``.recons[idx_im].recon[0]`` (the
                pixel-unit ``(3, H, W)`` parameter-map reconstruction for
                the selected patch) and ``.imager`` (supplying the
                ``frompix`` pixel-to-physical-unit conversion).

        Returns:
            numpy.ndarray: The physical-unit ``(3, H, W)``
            intensity/velocity/line-width parameter-map array for the
            selected patch, as returned by ``Rec.imager.frompix(...,
            width_unit='km/s', array=True)``.
        """
        return Rec.imager.frompix(Rec.recons[idx_im].recon[0], width_unit='km/s', array=True)

    true = Rec_unet.sources[idx_im].param3d.copy()
    rest_wl = getattr(Rec_unet.sources[idx_im], 'rest_wavelength', 195.117937907451)
    true[2] = true[2] * SPEED_OF_LIGHT / rest_wl

    recs = [true, to_phys(Rec_unet), to_phys(Rec_mart), to_phys(Rec_map1d)]
    titles = ['Ground Truth', 'U-Net', 'MART', '1D MAP']
    cmaps = ['hot', 'seismic', 'plasma']
    pnames = ['Intensity', 'Velocity', 'Line Width']

    fig, ax = plt.subplots(3, 4, figsize=(10, 7))
    for row in range(3):
        vmin, vmax = true[row].min(), true[row].max()
        for col in range(4):
            ax[row, col].imshow(recs[col][row], vmin=vmin, vmax=vmax, cmap=cmaps[row])
            ax[row, col].set_xticks([]); ax[row, col].set_yticks([])
            if row == 0:
                ax[row, col].set_title(titles[col], fontsize=20, fontweight='bold')
        ax[row, 0].set_ylabel(pnames[row], fontsize=18, fontweight='bold')
    plt.tight_layout()
    fig.savefig(outpath, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"  wrote {outpath}")


def figure_joint_scatter(dirs, outpath, config='K_3_dbsnr_None'):
    """Generate and save the joint estimated-vs-true scatter/hexbin
    comparison figure ("Fig. scatter" in the paper): a 3-row (parameter)
    x 3-column (method) grid of hexbin density plots with Pearson
    correlation annotations, pooling every validation patch's pixels for
    the requested sweep configuration.

    Loads each method's pickled results object (via ``_load_rec``),
    converts every validation patch's ground-truth and reconstructed
    parameter maps into shared physical units (intensity in erg cm⁻² s⁻¹
    sr⁻¹, velocity and line width in km/s -- ground truth converted via
    ``true[2] * SPEED_OF_LIGHT / rest_wl``, reconstructions via each
    method's own ``imager.frompix``), flattens and concatenates all
    patches' pixels per parameter into pooled 1D arrays, and for each
    (parameter, method) pair renders a hexbin density plot of estimated
    vs. true values (axis limits clipped to the ``[0.1, 99.9]``
    percentile range of the truth, with a diagonal ``y=x`` reference
    line and a Pearson-``r`` annotation box), assembling the full 3x3
    grid (rows = ``['Intensity', 'Velocity', 'Line Width']``, columns =
    ``['U-Net', 'MART', '1D MAP']``) and saving it to ``outpath`` at
    300 DPI.

    Args:
        dirs (dict[str, str]): Mapping from method key (``'unet'``,
            ``'mart'``, ``'1dmap'``) to that method's ``run_comparison.py``
            output directory, forwarded to ``_load_rec``.
        outpath (str): Filesystem path (including filename) where the
            rendered figure PNG is saved via ``fig.savefig``.
        config (str): Sweep-configuration key (e.g. ``'K_3_dbsnr_None'``)
            selecting which per-configuration ``Rec.pickle`` to load for
            each method, forwarded to ``_load_rec``. Defaults to
            ``'K_3_dbsnr_None'`` (3 projections, noiseless).

    Returns:
        None: Saves the figure to ``outpath``, closes it, and prints a
        confirmation message; does not return a value.
    """
    Rec_unet = _load_rec(dirs['unet'], config)
    Rec_mart = _load_rec(dirs['mart'], config)
    Rec_map1d = _load_rec(dirs['1dmap'], config)

    truths, ru, rm, rr = [], [], [], []
    for i in range(len(Rec_unet.sources)):
        rest_wl = getattr(Rec_unet.sources[i], 'rest_wavelength', 195.117937907451)
        true = Rec_unet.sources[i].param3d.copy()
        true[2] = true[2] * SPEED_OF_LIGHT / rest_wl
        truths.append(true.reshape(3, -1))
        ru.append(Rec_unet.imager.frompix(Rec_unet.recons[i].recon[0], width_unit='km/s', array=True).reshape(3, -1))
        rm.append(Rec_map1d.imager.frompix(Rec_map1d.recons[i].recon[0], width_unit='km/s', array=True).reshape(3, -1))
        rr.append(Rec_mart.imager.frompix(Rec_mart.recons[i].recon[0], width_unit='km/s', array=True).reshape(3, -1))
    truth = np.concatenate(truths, axis=1)
    methods = [('U-Net', np.concatenate(ru, axis=1)),
               ('MART', np.concatenate(rr, axis=1)),
               ('1D MAP', np.concatenate(rm, axis=1))]
    pnames = ['Intensity', 'Velocity', 'Line Width']
    punits = [r'erg cm$^{-2}$ s$^{-1}$ sr$^{-1}$', r'km s$^{-1}$', r'km s$^{-1}$']

    fig, axes = plt.subplots(3, 3, figsize=(12, 10))
    for col, (mname, rec) in enumerate(methods):
        for row in range(3):
            ax = axes[row, col]
            t, r = truth[row], rec[row]
            lo, hi = np.percentile(t, 0.1), np.percentile(t, 99.9)
            hb = ax.hexbin(t, r, gridsize=80, mincnt=1, cmap='viridis', extent=[lo, hi, lo, hi])
            ax.plot([lo, hi], [lo, hi], 'k--', lw=1.5, alpha=0.8)
            ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
            ax.text(0.04, 0.95, f'r = {np.corrcoef(t, r)[0, 1]:.3f}', transform=ax.transAxes,
                    fontsize=13, va='top', ha='left',
                    bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.7))
            if row == 0:
                ax.set_title(mname, fontsize=17, fontweight='bold', pad=8)
            if col == 0:
                ax.annotate(pnames[row], xy=(-0.38, 0.5), xycoords='axes fraction',
                            fontsize=17, fontweight='bold', ha='center', va='center', rotation=90,
                            annotation_clip=False)
            ax.set_ylabel(f'Estimated [{punits[row]}]', fontsize=12)
            ax.set_xlabel(f'True [{punits[row]}]', fontsize=12)
            fig.colorbar(hb, ax=ax, pad=0.02)
    plt.tight_layout()
    fig.savefig(outpath, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"  wrote {outpath}")


def figure_bar_charts(dirs, outpath):
    """Generate and save the RMSE/bias sweep bar-chart comparison figure
    ("Fig. compsweep" in the paper): a 2-row (sweep variable) x 3-column
    (parameter) grid of grouped bar charts comparing the three methods'
    error statistics across the number-of-projections (``K``) sweep and
    the SNR (``gamma``) sweep, built entirely from each method's
    precomputed ``results_summary.pickle`` (no raw reconstructions are
    loaded).

    Loads each method's summary dict (via the nested ``load_summary``
    helper, keyed by method name), then uses the nested ``collect``
    helper to assemble, for a given list of ``(K, gamma)`` sweep keys, a
    nested ``{method: {'RMSE': [...], 'Bias': [...]}}`` structure holding
    one length-``len(keys)`` list per physical parameter (intensity,
    velocity, line width) -- substituting NaN placeholders for any
    missing sweep key. Builds two such collections: ``k_data`` (varying
    ``K`` over ``[2, 3, 4, 5]`` at fixed noiseless ``gamma=None``) and
    ``g_data`` (varying ``gamma`` over ``[10, 20, 30, None]`` at fixed
    ``K=3``). Renders a 2x3 grid of grouped bar charts -- each subplot
    overlaying, per method, a wide semi-transparent "RMSE" bar and a
    narrower opaque "Bias" bar at the same x-position (color-coded per
    method via the shared ``colors`` mapping) -- with a custom combined
    legend (method-color patches plus RMSE/Bias bar-style explainer
    lines) placed above the grid, and saves the result to ``outpath`` at
    300 DPI.

    Args:
        dirs (dict[str, str]): Mapping from method key (``'unet'``,
            ``'mart'``, ``'1dmap'``) to that method's ``run_comparison.py``
            output directory; each directory is expected to contain a
            ``results_summary.pickle`` loaded by ``load_summary``.
        outpath (str): Filesystem path (including filename) where the
            rendered figure PNG is saved via ``fig.savefig``.

    Returns:
        None: Saves the figure to ``outpath``, closes it, and prints a
        confirmation message; does not return a value.
    """
    def load_summary(d):
        """Load a single method's precomputed sweep-results summary
        dictionary from its output directory.

        Args:
            d (str): Path to a method's ``run_comparison.py`` output
                directory containing a ``results_summary.pickle`` file.

        Returns:
            dict: The unpickled summary dictionary, mapping sweep keys
            (e.g. ``(K, gamma)`` tuples such as ``(3, None)`` or
            ``(3, 10)``) to per-key result dicts holding at least
            ``'rmse'`` and ``'bias'`` entries -- each a length-3 sequence
            of per-parameter (intensity, velocity, line width) values, as
            consumed by the enclosing ``collect`` helper.
        """
        with open(os.path.join(d, 'results_summary.pickle'), 'rb') as f:
            return pickle.load(f)
    summ = {'U-Net': load_summary(dirs['unet']),
            'MART': load_summary(dirs['mart']),
            '1D MAP': load_summary(dirs['1dmap'])}

    methods = ['U-Net', 'MART', '1D MAP']
    colors = {'U-Net': '#0072B2', 'MART': '#D55E00', '1D MAP': '#009E73'}
    K_vals = [2, 3, 4, 5]
    gamma_vals = ['10', '20', '30', r'$\infty$']
    gamma_keys = [10, 20, 30, None]
    params = ['Intensity', 'Velocity', 'Line Width']

    # data[sweep][method]['RMSE'/'Bias'] -> list of length-3 (param) arrays over x
    def collect(keys):
        """Assemble per-method, per-parameter RMSE and bias series across
        a list of sweep keys, pulling each value from the pre-loaded
        ``summ`` summary dictionaries (substituting NaNs for any sweep
        key missing from a method's summary).

        For every method and every requested ``key`` (an ``(K, gamma)``
        tuple), looks up ``summ[m].get(key, {'rmse': [nan]*3, 'bias':
        [nan]*3})`` and appends each of the 3 per-parameter RMSE/bias
        values onto the corresponding parameter's running list, producing
        one length-``len(keys)`` series per ``(method, 'RMSE'|'Bias',
        parameter)`` combination -- directly consumable as bar-chart
        y-values by the enclosing ``figure_bar_charts``.

        Args:
            keys (list[tuple]): List of sweep keys (e.g. ``[(K, None) for
                K in K_vals]`` or ``[(3, g) for g in gamma_keys]``) to
                look up in each method's summary dict, in the order the
                resulting series should be ordered along the x-axis.

        Returns:
            dict: A nested dict ``{method: {'RMSE': [list_int, list_vel,
            list_width], 'Bias': [list_int, list_vel, list_width]}}``
            where each inner list has length ``len(keys)`` and holds the
            corresponding per-key RMSE or bias value (or NaN if that key
            was absent from the method's summary) for one physical
            parameter (intensity, velocity, line width, in that order).
        """
        out = {m: {'RMSE': [[], [], []], 'Bias': [[], [], []]} for m in methods}
        for m in methods:
            for key in keys:
                res = summ[m].get(key, {'rmse': [np.nan] * 3, 'bias': [np.nan] * 3})
                for p in range(3):
                    out[m]['RMSE'][p].append(res['rmse'][p])
                    out[m]['Bias'][p].append(res['bias'][p])
        return out

    k_data = collect([(K, None) for K in K_vals])
    g_data = collect([(3, g) for g in gamma_keys])

    x_k, x_g = np.arange(len(K_vals)), np.arange(len(gamma_vals))
    w_rmse, w_bias = 0.25, 0.12
    y_labels = [r'Intensity Error (erg cm$^{-2}$ s$^{-1}$ sr$^{-1}$)',
                r'Velocity Error (km s$^{-1}$)', r'Line Width Error (km s$^{-1}$)']

    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    rows = [(0, k_data, x_k, K_vals, 'Number of Projections (K)'),
            (1, g_data, x_g, gamma_vals, r'SNR ($\gamma$)')]
    for row, data, x_arr, x_labels, x_title in rows:
        for col, param in enumerate(params):
            ax = axes[row, col]
            if row == 0:
                ax.set_title(param, fontsize=16, pad=15, fontweight='bold')
            ax.set_xlabel(x_title, labelpad=2)
            ax.set_ylabel(y_labels[col], labelpad=10)
            for i, m in enumerate(methods):
                off = (i - 1) * w_rmse
                ax.bar(x_arr + off, data[m]['RMSE'][col], w_rmse, color=colors[m],
                       alpha=0.25, edgecolor=colors[m], linewidth=1.5, zorder=2)
                ax.bar(x_arr + off, data[m]['Bias'][col], w_bias, color=colors[m],
                       alpha=1.0, zorder=3)
            ax.set_xticks(x_arr); ax.set_xticklabels(x_labels)
            ax.axhline(0, color='black', linewidth=1.2, zorder=1)
            ax.grid(axis='y', linestyle='--', alpha=0.5, zorder=0)

    mh = [Patch(facecolor=colors[m], edgecolor=colors[m], label=m) for m in methods]
    xh = [Line2D([0], [0], color='gray', alpha=0.3, linewidth=14, solid_capstyle='butt', label='RMSE (Wide Bar)'),
          Line2D([0], [0], color='gray', alpha=1.0, linewidth=5, solid_capstyle='butt', label='Bias (Inner Bar)')]
    leg1 = fig.legend(handles=mh, loc='upper center', bbox_to_anchor=(0.35, 0.98), ncol=3, frameon=False, fontsize=14)
    fig.legend(handles=xh, loc='upper center', bbox_to_anchor=(0.75, 0.98), ncol=2, frameon=False, fontsize=14)
    fig.add_artist(leg1)
    plt.tight_layout(rect=[0, 0, 1, 0.92], h_pad=3.0)
    fig.savefig(outpath, dpi=300)
    plt.close(fig)
    print(f"  wrote {outpath}")


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--unet-dir', required=True, help='run_comparison output dir for --method unet')
    p.add_argument('--mart-dir', required=True, help='run_comparison output dir for --method mart')
    p.add_argument('--1dmap-dir', required=True, dest='onedmap_dir',
                   help='run_comparison output dir for --method 1dmap')
    p.add_argument('--config', default='K_3_dbsnr_None',
                   help='config for recons_final / joint_scatter (default: K=3 noiseless)')
    p.add_argument('--idx', type=int, default=13, help='patch index for recons_final')
    args = p.parse_args()

    dirs = {'unet': args.unet_dir, 'mart': args.mart_dir, '1dmap': args.onedmap_dir}
    outdir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'outputs', 'figures')
    os.makedirs(outdir, exist_ok=True)

    print("Generating figures...")
    figure_recons_final(dirs, os.path.join(outdir, 'recons_final.png'), config=args.config, idx_im=args.idx)
    figure_joint_scatter(dirs, os.path.join(outdir, 'joint_scatter.png'), config=args.config)
    figure_bar_charts(dirs, os.path.join(outdir, 'bar_charts.png'))
    print(f"Done. Figures in {outdir}/")
