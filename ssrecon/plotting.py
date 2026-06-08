import matplotlib.pyplot as plt
import matplotlib
import seaborn as sns
import numpy as np
import torch, os
from ssrecon.measure import compare_ssim, nrmse
from ssrecon.data_loader import param_inv_transform, meas_inv_transform

def scatter_hexbin(true, rec, method_name='', save=False, savepath=None, show=True):
    """Render a 1x3 grid of hexbin scatter plots comparing ground-truth vs.
    estimated values for intensity, velocity, and line width, each
    annotated with a Pearson correlation coefficient and a 1:1 reference
    line.

    For each of the three channels, the plotted axis range is set to the
    ``[0.1, 99.9]`` percentile range of the ground-truth values (to
    suppress the influence of outliers on the displayed range), a hexbin
    density plot of estimate vs. truth is drawn with a shared colorbar, a
    dashed black 1:1 reference line is overlaid, and the Pearson
    correlation coefficient between the flattened truth and estimate is
    printed in the corner. If both ``save`` and (the negation of) ``show``
    are set, the function temporarily switches to the non-interactive
    ``'Agg'`` ``matplotlib`` backend for headless rendering and restores
    ``'QtAgg'`` afterward.

    Args:
        true (array-like): Flattened ground-truth values of shape
            ``(3, N)``, in physical units ``[erg/cm^2/s/sr, km/s, km/s]``
            for the three channels (intensity, velocity, line width).
        rec (array-like): Flattened reconstructed/estimated values of
            shape ``(3, N)``, in the same units and channel ordering as
            ``true``.
        method_name (str): Name of the reconstruction method, used as the
            figure's overall suptitle (omitted if empty). Defaults to
            ``''``.
        save (bool): If True (and ``savepath`` is given), save the figure
            to ``savepath`` as a transparent, 300-dpi PNG with tight
            bounding box. Defaults to False.
        savepath (str, optional): Full file path to save the figure to;
            required when ``save`` is True. Defaults to ``None``.
        show (bool): If True, display the figure interactively via
            ``plt.show()``. If False, close the figure instead (and, in
            combination with ``save``, switch to the ``'Agg'`` backend for
            headless rendering -- useful during training/pipeline runs).
            Defaults to True.

    Returns:
        matplotlib.figure.Figure: The created figure, containing the 1x3
        grid of hexbin scatter-plot axes (whether or not it was displayed
        or saved).
    """
    import matplotlib
    true = np.asarray(true)
    rec  = np.asarray(rec)

    param_names = ['Intensity', 'Velocity', 'Line Width']
    param_units = [r'erg cm$^{-2}$ s$^{-1}$ sr$^{-1}$', r'km s$^{-1}$', r'km s$^{-1}$']

    if save and not show:
        matplotlib.use('Agg')

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for col in range(3):
        ax  = axes[col]
        t   = true[col]
        r   = rec[col]
        lo  = np.percentile(t, 0.1)
        hi  = np.percentile(t, 99.9)
        hb  = ax.hexbin(t, r, gridsize=80, mincnt=1, cmap='viridis',
                        extent=[lo, hi, lo, hi])
        ax.plot([lo, hi], [lo, hi], 'k--', lw=1.5, alpha=0.8)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        r_val = np.corrcoef(t, r)[0, 1]
        ax.text(0.04, 0.95, f'r = {r_val:.3f}', transform=ax.transAxes,
                fontsize=9, va='top', ha='left',
                bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.7))
        ax.set_title(param_names[col], fontsize=13, fontweight='bold')
        ax.set_xlabel(f'True [{param_units[col]}]', fontsize=9)
        ax.set_ylabel(f'Estimated [{param_units[col]}]', fontsize=9)
        fig.colorbar(hb, ax=ax, pad=0.02)

    if method_name:
        fig.suptitle(method_name, fontsize=13, y=1.02)
    plt.tight_layout()
    if save and savepath:
        fig.savefig(savepath, transparent=True, dpi=300, bbox_inches='tight')
    if show:
        plt.show()
    else:
        plt.close(fig)
        try:
            matplotlib.use('QtAgg')
        except Exception:
            pass
    return fig


def plot_recons(net, valloader, numim, savedir, denormalize=False, stats=None):
    """Run a trained network on one validation batch and save, for each of
    the first ``numim`` samples, a 3x3 grid figure comparing the input
    measurements, ground-truth parameter maps, and the network's
    predictions (annotated with per-channel SSIM/RMSE).

    Pulls a single batch from ``valloader``, runs the network in eval/
    no-grad mode, and (if ``denormalize`` is True) converts the
    measurements and parameter maps from normalized training-space units
    back to physical units via ``meas_inv_transform``/
    ``param_inv_transform`` (using ``stats`` and ``w_kms=True``, i.e.
    velocity/width reported in km/s) before computing metrics and
    plotting. Computes per-channel SSIM (``compare_ssim``) and RMSE
    (``nrmse`` with no normalization) between the (optionally
    denormalized) ground truth and predictions. For each of the first
    ``numim`` samples, saves a 3x3 ``imshow`` grid -- row 0: the input
    measurement planes (orders 0, -1, and +1, the last only if at least 3
    detector channels are present); row 1: the true intensity/velocity/
    line-width maps; row 2: the predicted maps, titled with their SSIM and
    RMSE values -- to ``<savedir>/recons_<i>.png``. Uses the
    non-interactive ``'Agg'`` backend during plotting (restoring
    ``'QtAgg'`` afterward) since this is intended for headless/pipeline
    use (e.g. periodic checkpoints during training).

    Args:
        net (torch.nn.Module): Trained network to evaluate; switched to
            eval mode internally (``net.eval()``).
        valloader (torch.utils.data.DataLoader): Validation data loader;
            only its first batch ``(x, y)`` is used.
        numim (int): Number of samples (from the start of the batch) to
            plot and save; clamped to the batch size.
        savedir (str): Directory path (with trailing separator expected,
            since filenames are built via string concatenation) to save
            the per-sample figures into; created if it does not exist.
        denormalize (bool): If True, convert measurements and parameter
            maps from normalized training-space values to physical units
            via ``meas_inv_transform``/``param_inv_transform`` (using
            ``stats``) before computing metrics and plotting. Defaults to
            False.
        stats (dict, optional): Normalization statistics dict, forwarded
            to ``meas_inv_transform``/``param_inv_transform`` when
            ``denormalize`` is True (required in that case; see
            ``ssrecon.data_loader`` for the expected key structure).
            Defaults to ``None``.

    Returns:
        None: Saves one PNG file per plotted sample to ``savedir`` (named
        ``recons_<i>.png``) as a side effect; does not return a value.
    """
    if not os.path.exists(savedir):
        os.mkdir(savedir)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    x, y = next(iter(valloader))
    numim = min(numim, x.shape[0])
    x = x.to(device=device, dtype=torch.float)
    y = np.array(y.cpu())
    net.eval()
    with torch.no_grad():
        out = net(x)
    out = np.array(out.cpu())
    x = np.array(x.cpu())
    if denormalize:
        out = param_inv_transform(out, w_kms=True, stats=stats)
        y = param_inv_transform(y, w_kms=True, stats=stats)
        x = meas_inv_transform(x, stats=stats)

    y1 = y
    ssims = compare_ssim(truth=y1, estimate=out)
    rmses = nrmse(truth=y1, estimate=out, normalization=None)
    ssims = ssims.squeeze()
    rmses = rmses.squeeze()

    matplotlib.use('Agg')
    for i in range(numim):
        fig, ax = plt.subplots(3,3, figsize=(13,7))
        im=ax[0,0].imshow(x[i,0], cmap='hot')
        ax[0,0].set_title('Meas 0')
        fig.colorbar(im, ax=ax[0,0])
        im=ax[0,1].imshow(x[i,1], cmap='hot')
        ax[0,1].set_title('Meas -1')
        fig.colorbar(im, ax=ax[0,1])
        if x.shape[1]>2: # this is to avoid error if numdetectors==2
            im=ax[0,2].imshow(x[i,2], cmap='hot')
            ax[0,2].set_title('Meas +1')
            fig.colorbar(im, ax=ax[0,2])
        im=ax[1,0].imshow(y[i,0], cmap='hot')
        ax[1,0].set_title('True Intensity')
        fig.colorbar(im, ax=ax[1,0])
        im=ax[1,1].imshow(y[i,1], cmap='seismic')
        ax[1,1].set_title('True Velocity')
        fig.colorbar(im, ax=ax[1,1])
        im=ax[1,2].imshow(y[i,2], cmap='plasma')
        ax[1,2].set_title('True Linewidth')
        fig.colorbar(im, ax=ax[1,2])
        im=ax[2,0].imshow(out[i,0], cmap='hot')
        ax[2,0].set_title(
            'Predicted Intensity\n SSIM={:.3f} - RMSE={:.2e} erg/cm²/s/sr'.format(
                ssims[i,0], rmses[i,0]
            )
        )
        fig.colorbar(im, ax=ax[2,0])
        im=ax[2,1].imshow(out[i,1], cmap='seismic')
        ax[2,1].set_title(
            'Predicted Velocity\n SSIM={:.3f} - RMSE={:.2f} km/s'.format(
                ssims[i,1], rmses[i,1]
            )
        )
        fig.colorbar(im, ax=ax[2,1])
        im=ax[2,2].imshow(out[i,2], cmap='plasma')
        ax[2,2].set_title(
            'Predicted Linewidth\n SSIM={:.3f} - RMSE={:.2f} km/s'.format(
                ssims[i,2], rmses[i,2]
            )
        )
        fig.colorbar(im, ax=ax[2,2])

        plt.tight_layout()
        plt.savefig(savedir+f'recons_{i}.png', dpi=300)
        plt.close()
    plt.close('all')
    try:
        matplotlib.use('QtAgg')
    except:
        pass

def stat_plotter(ssims, rmses, savedir):
    """Plot and save per-channel histograms of SSIM and RMSE values across
    a validation set, as two separate 1x3 figures with mean-value
    annotations and reference lines.

    Builds a 1x3 grid of SSIM histograms (one per channel: intensity,
    velocity, line width), each titled with and marked (via a vertical
    line) at its channel-wise mean, and saves it to
    ``<savedir>/ssim_stats.png``; then builds an analogous 1x3 grid of
    RMSE histograms (with channel-appropriate physical units in the axis
    labels and titles -- ``erg/cm^2/s/sr`` for intensity, ``km/s`` for
    velocity and line width) and saves it to
    ``<savedir>/rmse_stats.png``. Uses the non-interactive ``'Agg'``
    backend during plotting (restoring ``'QtAgg'`` afterward) for headless
    rendering.

    Args:
        ssims (numpy.ndarray): Array of shape ``(N, 3)`` holding
            per-sample, per-channel SSIM values (channels ordered
            intensity, velocity, line width).
        rmses (numpy.ndarray): Array of shape ``(N, 3)`` holding
            per-sample, per-channel RMSE values, in physical units
            (``erg/cm^2/s/sr`` for intensity, ``km/s`` for velocity and
            line width), in the same channel ordering as ``ssims``.
        savedir (str): Directory path (with trailing separator expected,
            since filenames are built via string concatenation) to save
            ``ssim_stats.png`` and ``rmse_stats.png`` into.

    Returns:
        None: Saves two PNG files (``ssim_stats.png``, ``rmse_stats.png``)
        to ``savedir`` as a side effect; does not return a value.
    """
    matplotlib.use('Agg')
    fig, ax = plt.subplots(1,3, figsize=(12.6,4.8))
    ax[0].hist(ssims[:,0], bins=20)
    ax[0].set_title('Intensity SSIM\n Mean SSIM={:.3f}'.format(ssims[:,0].mean()))
    ax[0].set_xlabel('SSIM')
    ax[0].set_ylabel('Counts')
    ax[0].axvline(ssims[:,0].mean(), color='r')
    ax[1].hist(ssims[:,1], bins=20)
    ax[1].set_title('Velocity SSIM\n Mean SSIM={:.3f}'.format(ssims[:,1].mean()))
    ax[1].set_xlabel('SSIM')
    ax[1].set_ylabel('Counts')
    ax[1].axvline(ssims[:,1].mean(), color='r')
    ax[2].hist(ssims[:,2], bins=20)
    ax[2].set_title('Linewidth SSIM\n Mean SSIM={:.3f}'.format(ssims[:,2].mean()))
    ax[2].set_xlabel('SSIM')
    ax[2].set_ylabel('Counts')
    ax[2].axvline(ssims[:,2].mean(), color='r')
    plt.tight_layout()
    plt.savefig(savedir+'ssim_stats.png', dpi=300)

    fig, ax = plt.subplots(1,3, figsize=(12.6,4.8))
    ax[0].hist(rmses[:,0], bins=20)
    ax[0].set_title('Intensity RMSE\n Mean={:.2e} erg/cm²/s/sr'.format(rmses[:,0].mean()))
    ax[0].set_xlabel('RMSE [erg/cm²/s/sr]')
    ax[0].set_ylabel('Counts')
    ax[0].axvline(rmses[:,0].mean(), color='r')
    ax[1].hist(rmses[:,1], bins=20)
    ax[1].set_title('Velocity RMSE\n Mean={:.2f} km/s'.format(rmses[:,1].mean()))
    ax[1].set_xlabel('RMSE [km/s]')
    ax[1].set_ylabel('Counts')
    ax[1].axvline(rmses[:,1].mean(), color='r')
    ax[2].hist(rmses[:,2], bins=20)
    ax[2].set_title('Linewidth RMSE\n Mean={:.2f} km/s'.format(rmses[:,2].mean()))
    ax[2].set_xlabel('RMSE [km/s]')
    ax[2].set_ylabel('Counts')
    ax[2].axvline(rmses[:,2].mean(), color='r')
    plt.tight_layout()
    plt.savefig(savedir+'rmse_stats.png', dpi=300)
    plt.close('all')
    try:
        matplotlib.use('QtAgg')
    except:
        pass

def joint_plotter(truth, recon, savedir):
    """Plot and save a battery of seaborn hexbin joint-distribution plots
    characterizing per-channel reconstruction error distributions and
    cross-channel error dependence on intensity, across a validation set.

    Computes the per-channel bias (``mean(recon - truth)``) and error
    standard deviation (``std(recon - truth)``) over the flattened sample
    axis, then produces and saves five hexbin joint plots (each titled
    with its bias/std in channel-appropriate physical units and with
    fixed, channel-tuned axis limits chosen to focus on the bulk of the
    distribution): (1) intensity value vs. intensity error
    (``intensity_stats.png``), (2) velocity value vs. velocity error
    (``velocity_stats.png``), (3) line-width value vs. line-width error
    (``linewidth_stats.png``), (4) intensity value vs. velocity error --
    cross-channel dependence (``velocity_stats_vs_inten.png``), and (5)
    intensity value vs. line-width error -- cross-channel dependence
    (``linewidth_stats_vs_inten.png``). Uses the non-interactive ``'Agg'``
    backend during plotting (restoring ``'QtAgg'`` afterward) for headless
    rendering.

    Args:
        truth (numpy.ndarray): Array of shape ``(3, N)`` holding flattened
            ground-truth values for the three channels (intensity in
            erg/cm^2/s/sr, velocity and line width in km/s).
        recon (numpy.ndarray): Array of shape ``(3, N)`` holding flattened
            reconstructed/predicted values, in the same units and channel
            ordering as ``truth``.
        savedir (str): Directory path (with trailing separator expected,
            since filenames are built via string concatenation) to save
            the five output PNGs into.

    Returns:
        None: Saves five PNG files (``intensity_stats.png``,
        ``velocity_stats.png``, ``linewidth_stats.png``,
        ``velocity_stats_vs_inten.png``,
        ``linewidth_stats_vs_inten.png``) to ``savedir`` as a side effect;
        does not return a value.
    """
    est_bias = np.mean(recon - truth, axis=1)
    est_std = np.std(recon - truth, axis=1)

    matplotlib.use('Agg')
    # fg=sns.jointplot(x=truth[0], y=recon[0]-truth[0], kind='hex', gridsize=100)
    fg=sns.jointplot(x=truth[0], y=recon[0]-truth[0], xlim=[0,5e3], ylim=[-2e2,2e2], kind='hex', gridsize=100)
    fg.figure.suptitle('Intensity Error Distribution\n Bias: {:.2e} erg/cm²/s/sr - Error Std: {:.2e} erg/cm²/s/sr'.format(est_bias[0], est_std[0]))
    fg.set_axis_labels('Intensity [erg/cm²/s/sr]', 'Intensity Error [erg/cm²/s/sr]')
    fg.figure.tight_layout()
    plt.grid(which='both', axis='both')
    plt.savefig(savedir+'intensity_stats.png', dpi=300)
    # fg=sns.jointplot(x=truth[1], y=recon[1]-truth[1], kind='hex', gridsize=100)
    fg=sns.jointplot(x=truth[1], y=recon[1]-truth[1], kind='hex', xlim=[-15,15], ylim=[-15,15], gridsize=300)
    fg.figure.suptitle('Velocity Error Distribution\n Bias: {:.2f} km/s - Error Std: {:.2f} km/s'.format(est_bias[1], est_std[1]))
    fg.set_axis_labels('Velocity [km/s]', 'Velocity Error [km/s]')
    fg.figure.tight_layout()
    plt.grid(which='both', axis='both')
    plt.savefig(savedir+'velocity_stats.png', dpi=300)
    # fg=sns.jointplot(x=truth[2], y=recon[2]-truth[2], kind='hex', gridsize=100)
    fg=sns.jointplot(x=truth[2], y=recon[2]-truth[2], xlim=[35,60], ylim=[-8,8], kind='hex', gridsize=100)
    fg.figure.suptitle('Linewidth Error Distribution\n Bias: {:.2f} km/s - Error Std: {:.2f} km/s'.format(est_bias[2], est_std[2]))
    fg.set_axis_labels('Linewidth [km/s]', 'Linewidth Error [km/s]')
    fg.figure.tight_layout()
    plt.grid(which='both', axis='both')
    plt.savefig(savedir+'linewidth_stats.png', dpi=300)

    # Cross dependence of vel&width errors on intensity
    fg=sns.jointplot(x=truth[0], y=recon[1]-truth[1], xlim=[0,5e3], ylim=[-8,8], kind='hex', gridsize=100)
    # fg=sns.jointplot(x=truth[0], y=recon[1]-truth[1], kind='hex', ylim=[-0.4,0.4], gridsize=100)
    fg.figure.suptitle('Velocity Error vs Intensity\n Bias: {:.2f} km/s - Error Std: {:.2f} km/s'.format(est_bias[1], est_std[1]))
    fg.set_axis_labels('Intensity [erg/cm²/s/sr]', 'Velocity Error [km/s]')
    fg.figure.tight_layout()
    plt.savefig(savedir+'velocity_stats_vs_inten.png', dpi=300)
    fg=sns.jointplot(x=truth[0], y=recon[2]-truth[2], xlim=[0,5e3], ylim=[-8,8], kind='hex', gridsize=100)
    # fg=sns.jointplot(x=truth[0], y=recon[2]-truth[2], kind='hex', ylim=[-0.5,0.5], gridsize=100)
    fg.figure.suptitle('Linewidth Error vs Intensity\n Bias: {:.2f} km/s - Error Std: {:.2f} km/s'.format(est_bias[2], est_std[2]))
    fg.set_axis_labels('Intensity [erg/cm²/s/sr]', 'Linewidth Error [km/s]')
    fg.figure.tight_layout()
    plt.savefig(savedir+'linewidth_stats_vs_inten.png', dpi=300)

    plt.close('all')
    try:
        matplotlib.use('QtAgg')
    except:
        pass

def plot_val_stats(net, valloader, savedir, stats=None):
    """Evaluate a trained network over an entire validation set, computing
    per-sample/per-channel SSIM and RMSE in physical units, accumulating
    flattened ground-truth/prediction value vectors (capped to the first
    10,000 samples), and producing the full suite of summary plots
    (``stat_plotter`` histograms and ``joint_plotter`` error-distribution
    plots).

    Iterates ``valloader`` in eval/no-grad mode; for every batch, runs the
    network, denormalizes both the predictions and the ground truth from
    training-space to physical units via ``param_inv_transform`` (with
    ``w_kms=True``) and the inputs via ``meas_inv_transform`` (using
    ``stats``), computes per-sample/per-channel SSIM (``compare_ssim``)
    and RMSE (``nrmse``, no normalization), and accumulates them. While
    the running sample count is below 10,000, also accumulates flattened
    ``(3, total_pixels)``-shaped ground-truth and prediction vectors
    (reshaped via ``transpose(1,0,2,3).reshape(3,-1).transpose(1,0)``) for
    the joint-distribution plots -- this cap keeps memory bounded for
    large validation sets while still giving representative error
    statistics. Finally calls ``stat_plotter`` and ``joint_plotter`` with
    the accumulated arrays to produce and save the summary figures in
    ``savedir``.

    Args:
        net (torch.nn.Module): Trained network to evaluate; switched to
            eval mode internally (``net.eval()``).
        valloader (torch.utils.data.DataLoader): Validation data loader to
            iterate completely.
        savedir (str): Directory path passed through to ``stat_plotter``
            and ``joint_plotter`` for saving the summary figures.
        stats (dict, optional): Normalization statistics dict, forwarded
            to ``param_inv_transform``/``meas_inv_transform`` for
            denormalization (see ``ssrecon.data_loader`` for the expected
            key structure). Defaults to ``None``.

    Returns:
        tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray, numpy.ndarray]:
            ``ssims`` -- array of shape ``(N_total, 3)`` of per-sample,
            per-channel SSIM values across the whole validation set.
            ``rmses`` -- array of shape ``(N_total, 3)`` of per-sample,
            per-channel RMSE values (physical units) across the whole
            validation set.
            ``yvec`` -- array of shape ``(3, M)`` of flattened
            ground-truth values (``M`` capped at roughly 10,000 samples'
            worth of pixels), in physical units, for the joint plots.
            ``outvec`` -- array of shape ``(3, M)`` of flattened predicted
            values corresponding elementwise to ``yvec``, in physical
            units, for the joint plots.
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net.eval()

    ssims=[]
    rmses=[]
    yvec=[]
    outvec=[]
    for i, data in enumerate(valloader):
        # get the inputs
        inputs = data[0].to(device=device, dtype=torch.float)
        true_outputs = np.array(data[1].cpu())
        y1 = true_outputs

        with torch.no_grad():
            outputs = net(inputs)
            outputs = np.array(outputs.cpu())
            outputs = param_inv_transform(outputs, w_kms=True, stats=stats)
            y1 = param_inv_transform(y1, w_kms=True, stats=stats)
            inputs = meas_inv_transform(inputs, stats=stats)
            ssim0 = compare_ssim(truth=y1, estimate=outputs)
            rmse0 = nrmse(truth=y1, estimate=outputs, normalization=None)
            ssims.extend(ssim0.squeeze())
            rmses.extend(rmse0.squeeze())
            if i*valloader.batch_size<10000:
                yvec.extend(y1.transpose(1,0,2,3).reshape(3,-1).transpose(1,0))
                outvec.extend(outputs.transpose(1,0,2,3).reshape(3,-1).transpose(1,0))

    ssims = np.array(ssims)
    rmses = np.array(rmses)
    yvec = np.array(yvec).transpose(1,0)
    outvec = np.array(outvec).transpose(1,0)

    stat_plotter(ssims, rmses, savedir)
    joint_plotter(yvec, outvec, savedir)

    return ssims, rmses, yvec, outvec

