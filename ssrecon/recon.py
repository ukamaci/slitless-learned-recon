import copy, glob, time, os, eispac
import numpy as np
import matplotlib.pyplot as plt
from ssrecon.forward import Source, forward_op_tomo_3d, add_noise, datacube_generator, tomomtx_gen
from ssrecon.measure import compare_ssim
from ssrecon.evaluate import net_loader, predict, load_model_stats
from ssrecon.data_loader import meas_transform as unet_meas_transform, param_inv_transform
from scipy.optimize import minimize
from scipy.ndimage import convolve
from joblib import Parallel, delayed

# Repo-relative resource locations (this file lives at <repo>/ssrecon/recon.py)
_PKG_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_PKG_DIR)
MODELS_DIR = os.path.join(_REPO_ROOT, 'models')
TEMPLATE_FILEPATH = os.path.join(_PKG_DIR, 'templates', 'fe_12_195_119.2c.template.h5')

class Reconstructor():
    """Drives a single-source reconstruction experiment: (optionally)
    simulates noisy measurements from an ``Imager``'s current source, runs
    a configurable solver over one or more noise realizations, and wraps
    the results (with metrics) in a ``Recon`` instance.

    The solver is any callable that accepts ``imager=<Imager>`` plus
    arbitrary keyword parameters (``**solver_params``) and returns
    ``(recon, loss)`` -- a pixel-unit parameter-map estimate and a loss
    trace. ``self.tomo`` is auto-detected from the solver's ``__name__``
    (set to True for ``'mart'``, ``'mart'``, ``'tomoinv'``, which
    require the tomographic 3D measurement model) and is forwarded to
    ``imager.get_measurements`` when (re-)simulating measurements.

    Args:
        imager (Imager): The imager instance providing the source,
            forward-model configuration, and (when ``simulate_meas`` is
            True) measurement simulation. Deep-copied on construction so
            that repeated/parallel ``Reconstructor`` runs do not mutate a
            shared imager.
        solver (Callable): Reconstruction algorithm to run; must accept
            ``imager=<Imager>`` and the keyword arguments in
            ``solver_params``, and return ``(recon, loss)`` where
            ``recon`` is a pixel-unit parameter-map estimate (or a stack
            of estimates) and ``loss`` is a loss-value trace.
        intenscale (float): Intensity scale factor recorded for use by the
            resulting ``Recon`` (and consistency with ``imager.intenscale``
            unit conventions). Defaults to 1.
        simulate_meas (bool): If True, call ``imager.get_measurements``
            once at the start of ``solve`` (using the imager's configured
            noise settings and ``self.tomo``) to (re-)generate
            ``imager.meas3dar``/``meas3dar_nn`` before running the solver
            over each realization. If False, the imager's existing
            measurements are reused (e.g. when measurements were supplied
            externally, as in ``Reconstructor_Multi``). Defaults to True.
        **solver_params: Additional keyword arguments forwarded verbatim
            to ``solver`` on every call.

    Attributes:
        imager (Imager): Deep copy of the supplied imager.
        source (Source): The imager's pixel-unit source
            (``imager.srpix``) at construction time, used as ground truth
            for evaluation.
        solver (Callable): The reconstruction solver.
        intenscale (float): Recorded intensity scale factor.
        solver_params (dict): Extra keyword arguments forwarded to
            ``solver``.
        simulate_meas (bool): Whether to (re-)simulate measurements at the
            start of ``solve``.
        tomo (bool): Whether the configured solver requires the
            tomographic 3D measurement model (auto-detected from
            ``solver.__name__``).
        num_realizations (int): Number of noise realizations requested in
            the most recent ``solve`` call.
        recons (Recon): The ``Recon`` instance wrapping the results of the
            most recent ``solve`` call (with metrics already computed via
            ``Recon.eval``).
        times (numpy.ndarray): Per-realization wall-clock solve times (in
            seconds) from the most recent ``solve`` call.
    """
    def __init__(
        self,
        *,
        imager=None,
        solver=None,
        intenscale=1,
        simulate_meas=True,
        **solver_params
    ):
        """Deep-copy the imager, record the source/solver/configuration,
        and auto-detect whether the solver requires the tomographic
        measurement model.

        Args:
            imager (Imager): Imager to deep-copy and use for measurement
                simulation/forward-model configuration.
            solver (Callable): Reconstruction solver returning
                ``(recon, loss)``; its ``__name__`` (if present) is
                checked against ``{'mart', 'mart', 'tomoinv'}`` to set
                ``self.tomo``.
            intenscale (float): Intensity scale factor to record. Defaults
                to 1.
            simulate_meas (bool): Whether ``solve`` should (re-)simulate
                measurements at its start. Defaults to True.
            **solver_params: Extra keyword arguments to forward to
                ``solver`` on every call.

        Returns:
            None: Initializes the instance attributes described in the
            class docstring; does not return a value.
        """
        self.imager = copy.deepcopy(imager)
        self.source = self.imager.srpix 
        self.solver = solver
        self.intenscale = intenscale
        self.solver_params = solver_params
        self.simulate_meas = simulate_meas
        self.tomo = True if hasattr(self.solver, '__name__') and self.solver.__name__ in ['mart', 'mart', 'tomoinv'] else False

    def solve(
        self,
        num_realizations=1
    ):
        """Run the configured solver over ``num_realizations`` independent
        noise realizations of the imager's measurements, timing each run,
        and package the results (with evaluation metrics) into a
        ``Recon``.

        If ``self.simulate_meas`` is True, first calls
        ``imager.get_measurements`` (with the imager's configured noise
        settings and ``self.tomo``) to establish the noise-free baseline
        ``imager.meas3dar_nn``. Then, for each of ``num_realizations``
        iterations: draws a fresh noisy measurement realization via
        ``add_noise`` applied to ``imager.meas3dar_nn`` (so every
        realization shares the same underlying noise-free signal but
        differs in its random noise draw), times and runs
        ``self.solver(imager=self.imager, **self.solver_params)`` to
        obtain ``(recon, loss)``, and accumulates the reconstruction,
        loss trace, and elapsed time. Finally wraps the stacked results in
        a ``Recon`` (passing ``self.source``/``self.intenscale`` for
        evaluation context), immediately calls ``Recon.eval()`` to compute
        its metrics, and stores it as ``self.recons``.

        Args:
            num_realizations (int): Number of independent noisy-
                measurement realizations to solve and accumulate. Defaults
                to 1.

        Returns:
            Recon: ``self.recons``, a ``Recon`` instance wrapping the
            stacked reconstructions (shape ``(num_realizations, 3, H, W)``),
            loss traces, and per-realization solve times, with evaluation
            metrics already computed.
        """
        self.num_realizations = num_realizations
        if self.simulate_meas:
            _ = self.imager.get_measurements(
                dbsnr=self.imager.dbsnr, max_count=self.imager.max_count, 
                avg_count=self.imager.avg_count,
                noise_model=self.imager.noise_model, tomo=self.tomo
            )
        recons = []
        losses = []
        times = []
        for i in range(num_realizations):
            self.imager.meas3dar = add_noise(
                self.imager.meas3dar_nn, dbsnr=self.imager.dbsnr, 
                max_count=self.imager.max_count, avg_count=self.imager.avg_count, 
                noise_model=self.imager.noise_model
            )

            t0 = time.time()
            recon, loss = self.solver(
                imager = self.imager,
                **self.solver_params
            )
            t1 = time.time()

            times.append(t1-t0)
            recons.append(recon)
            losses.append(loss)
        self.recons = Recon(recon=np.array(recons), losses=np.array(losses), 
            times=np.array(times), imager=self.imager, source=self.source,
            intenscale=self.intenscale)
        self.recons.eval()
        self.times = np.array(times)

        return self.recons
    

class Reconstructor_Multi():
    """Drives a batch of single-source ``Reconstructor`` runs over a stack
    of source parameter maps (and, optionally, externally-supplied
    measurements), collecting per-source reconstructions and a full set of
    pixel-/physical-unit error metrics into stacked arrays for downstream
    aggregate analysis.

    For each source ``i`` in ``param4dar``, builds a ``Source``, optionally
    rescales intensity (via a per-source ``intenscale`` derived from its
    peak intensity, when ``intenscaling`` is True -- this normalizes
    intensity dynamic range across sources of differing brightness before
    reconstruction), converts it to pixel units (or adopts it directly if
    already in pixel units), optionally injects externally-supplied
    measurements (``meas4dar[i]``, rescaled by ``intenscale``) bypassing
    the imager's own simulation, constructs and runs a ``Reconstructor``
    for that source, and accumulates its ``Recon`` results and the full
    battery of evaluation-metric arrays it computes
    (``ssim``/``rmse_pix``/``rmse_phy``/``mae_pix``/``mae_phy``/
    ``bias_pix``/``bias_phy`` and their ``_m`` "mean-baseline" analogues).

    Args:
        meas4dar (numpy.ndarray, optional): Stack of externally-supplied
            measurement arrays, shape ``(N, K, H, W)`` (one set of ``K``
            spectral-order measurement planes per source). When given,
            ``simulate_meas`` is set to False and these measurements
            (each divided by its source's ``intenscale``) are injected
            directly into the imager rather than simulated. Defaults to
            ``None``.
        imager (Imager): Shared imager instance whose configuration
            (forward model, noise settings, spectral orders, etc.) is
            reused (and per-source-mutated, e.g. ``intenscale``,
            ``srpix``) across all sources. Note this is *not*
            deep-copied here (unlike inside ``Reconstructor``, which
            receives and deep-copies it per source).
        param4dar (numpy.ndarray): Stack of source parameter maps, shape
            ``(N, 3, H, W)``, providing ``(intensity, velocity, width)``
            for each of the ``N`` sources to reconstruct.
        solver (Callable): Reconstruction algorithm forwarded to each
            per-source ``Reconstructor`` (see ``Reconstructor`` for its
            calling convention).
        pix (bool): Whether the maps in ``param4dar`` are already in pixel
            units (``True``, adopted directly as ``imager.srpix``) or in
            physical units (``False``, converted via ``imager.topix``).
        intenscaling (bool): If True, compute a per-source intensity scale
            factor as that source's peak intensity
            (``Sr.param3d[0].max()``) and assign it to
            ``imager.intenscale`` before reconstruction (and use it to
            rescale any externally-supplied measurements); if False, use a
            scale factor of 1 for every source. Defaults to False.
        **solver_params: Additional keyword arguments forwarded verbatim
            to every per-source ``Reconstructor`` (and thence to
            ``solver``).

    Attributes:
        imager (Imager): The shared imager instance, as given.
        meas4dar (numpy.ndarray or None): Externally-supplied measurement
            stack, as given.
        solver (Callable): The reconstruction solver.
        param4dar (numpy.ndarray): Source parameter-map stack, as given.
        solver_params (dict): Extra keyword arguments forwarded to each
            ``Reconstructor``.
        intenscaling (bool): Whether per-source intensity scaling is
            applied.
        pix (bool): Whether ``param4dar`` is in pixel units.
        simulate_meas (bool): ``False`` if ``meas4dar`` was supplied
            (externally-provided measurements are used directly),
            ``True`` otherwise (each ``Reconstructor`` simulates its own
            measurements).
        recons (list[Recon]): Per-source ``Recon`` results, in the order
            of ``param4dar``.
        sources (list[Source]): Per-source ``Source`` instances built from
            ``param4dar``.
        times (numpy.ndarray): Array of shape ``(N, num_realizations)`` of
            per-source, per-realization solve times.
        ssim, rmse_pix, rmse_phy, mae_pix, mae_phy, bias_pix, bias_phy
            (numpy.ndarray): Stacked per-source evaluation-metric arrays
            (each of shape ``(N, num_realizations, 3)``), collected from
            every ``Recon.eval()`` call -- structural similarity, RMSE/MAE/
            bias in pixel units, and RMSE/MAE/bias in physical units,
            respectively, comparing each reconstruction to its source's
            ground truth.
        ssim_m, rmse_pix_m, rmse_phy_m, mae_pix_m, mae_phy_m
            (numpy.ndarray): Stacked per-source analogues of the above
            metrics for the trivial "predict-the-spatial-mean" baseline
            (``Recon``'s ``_m`` attributes), enabling comparison of the
            solver's performance against this naive reference.
    """
    def __init__(
        self,
        *,
        meas4dar=None,
        imager=None,
        param4dar=None,
        solver=None,
        pix=None,
        intenscaling=False,
        **solver_params
    ):
        """Record the shared imager, source stack, solver configuration,
        and intensity-scaling/measurement-source options.

        Args:
            meas4dar (numpy.ndarray, optional): Externally-supplied
                measurement stack; if given, sets ``self.simulate_meas``
                to False. Defaults to ``None``.
            imager (Imager): Shared imager instance.
            param4dar (numpy.ndarray): Stack of source parameter maps,
                shape ``(N, 3, H, W)``.
            solver (Callable): Reconstruction solver forwarded to each
                per-source ``Reconstructor``.
            pix (bool): Whether ``param4dar`` is already in pixel units.
            intenscaling (bool): Whether to apply per-source
                peak-intensity scaling. Defaults to False.
            **solver_params: Extra keyword arguments forwarded to every
                per-source ``Reconstructor``.

        Returns:
            None: Initializes the instance attributes described in the
            class docstring (the metric/result accumulator attributes are
            populated by ``solve``, not here); does not return a value.
        """
        self.imager = imager
        self.meas4dar = meas4dar
        self.solver = solver
        self.param4dar = param4dar
        self.solver_params = solver_params
        self.intenscaling = intenscaling
        self.pix = pix
        self.simulate_meas = False if self.meas4dar is not None else True

    def solve(
        self,
        num_realizations=1
    ):
        """Reconstruct every source in ``param4dar`` (each with
        ``num_realizations`` noise realizations via a fresh
        ``Reconstructor``), and stack the resulting per-source
        reconstructions, solve times, and full battery of evaluation
        metrics into the instance's array attributes.

        For each source index ``i``: builds a ``Source`` from
        ``param4dar[i]``, computes its intensity scale factor (peak
        intensity if ``self.intenscaling`` else 1) and assigns it to
        ``self.imager.intenscale``, converts/adopts it into the imager's
        pixel-unit source representation (``imager.topix`` if
        ``self.pix`` is False, else direct assignment to
        ``imager.srpix``), injects the corresponding externally-supplied
        measurement (rescaled by the intensity scale) into
        ``imager.meas3dar``/``meas3dar_nn`` if ``self.meas4dar`` was
        given, constructs a ``Reconstructor`` with the per-source
        ``intenscale`` and ``self.simulate_meas``, runs its ``solve``,
        and appends/accumulates the resulting ``Recon``, solve times, and
        all of its evaluation-metric arrays
        (``ssim``/``rmse_pix``/``rmse_phy``/``mae_pix``/``mae_phy``/
        ``bias_pix``/``bias_phy`` and their ``_m`` baselines). After the
        loop, every accumulator list is converted to a stacked
        ``numpy.ndarray``.

        Args:
            num_realizations (int): Number of noise realizations to solve
                for each source, forwarded to every per-source
                ``Reconstructor.solve`` call. Defaults to 1.

        Returns:
            list[Recon]: ``self.recons``, the list of per-source ``Recon``
            instances, in the order of ``param4dar`` (the full set of
            stacked metric/time arrays are simultaneously populated as
            instance attributes -- see the class docstring's ``Attributes``
            section).
        """
        self.num_realizations = num_realizations

        self.recons = []
        self.sources = []
        self.times = []

        self.ssim = []
        self.rmse_pix = []
        self.rmse_phy = []
        self.mae_pix = []
        self.mae_phy = []
        self.bias_pix = []
        self.bias_phy = []
        self.ssim_m = []
        self.rmse_pix_m = []
        self.rmse_phy_m = []
        self.mae_pix_m = []
        self.mae_phy_m = []

        for i in range(self.param4dar.shape[0]):
            Sr = Source(
                param3d=self.param4dar[i],
                pix=self.pix
            )

            self.sources.append(Sr)

            intenscale = Sr.param3d[0].max() if self.intenscaling else 1
            self.imager.intenscale=intenscale
            
            if self.pix==False:
                self.imager.topix(Sr)
            else:
                self.imager.srpix = Sr

            if self.meas4dar is not None:
                self.imager.meas3dar_nn = self.meas4dar[i] / intenscale
                self.imager.meas3dar = self.meas4dar[i] / intenscale
            
            Rec = Reconstructor(
                imager=self.imager,
                solver=self.solver,
                intenscale=intenscale,
                simulate_meas=self.simulate_meas,
                **self.solver_params
            )

            recons = Rec.solve(num_realizations=self.num_realizations)
            self.recons.append(recons)
            self.times.append(Rec.times)

            self.ssim.append(recons.ssim)
            self.rmse_pix.append(recons.rmse_pix)
            self.rmse_phy.append(recons.rmse_phy)
            self.mae_pix.append(recons.mae_pix)
            self.mae_phy.append(recons.mae_phy)
            self.bias_pix.append(recons.bias_pix)
            self.bias_phy.append(recons.bias_phy)
            self.ssim_m.append(recons.ssim_m)
            self.rmse_pix_m.append(recons.rmse_pix_m)
            self.rmse_phy_m.append(recons.rmse_phy_m)
            self.mae_pix_m.append(recons.mae_pix_m)
            self.mae_phy_m.append(recons.mae_phy_m)

        self.times = np.array(self.times)
        self.ssim = np.array(self.ssim)
        self.rmse_pix = np.array(self.rmse_pix)
        self.rmse_phy = np.array(self.rmse_phy)
        self.mae_pix = np.array(self.mae_pix)
        self.mae_phy = np.array(self.mae_phy)
        self.bias_pix = np.array(self.bias_pix)
        self.bias_phy = np.array(self.bias_phy)
        self.ssim_m = np.array(self.ssim_m)
        self.rmse_pix_m = np.array(self.rmse_pix_m)
        self.rmse_phy_m = np.array(self.rmse_phy_m)
        self.mae_pix_m = np.array(self.mae_pix_m)
        self.mae_phy_m = np.array(self.mae_phy_m)
        
        return self.recons


class Recon():
    """Container for the results of one or more reconstruction
    realizations of a single source: the stacked pixel-unit estimates,
    their loss traces and solve times, and (via ``eval``) a full battery
    of pixel-/physical-unit error metrics compared against both the true
    source and a trivial spatial-mean baseline. Also provides
    visualization helpers (``plot``, ``plot_loss``).

    Instances of this class are created and populated by
    ``Reconstructor.solve`` (which immediately calls ``eval()`` on the
    result), so in normal use all of the metric attributes listed below
    are populated by the time the instance is returned to the caller.

    Args:
        recon (numpy.ndarray): Stacked pixel-unit reconstruction
            estimates, shape ``(num_realizations, 3, H, W)``.
        losses (numpy.ndarray): Stacked loss traces, shape
            ``(num_realizations, num_iterations)`` (or whatever shape the
            solver's loss output takes), one per realization.
        times (numpy.ndarray): Per-realization wall-clock solve times, in
            seconds, shape ``(num_realizations,)``.
        imager (Imager): The imager used to produce/evaluate the
            reconstructions; provides ``frompix`` for pixel-to-physical
            unit conversion in ``eval``.
        source (Source): The true source the reconstructions are being
            compared against (used as ground truth in ``plot`` and
            ``eval``).
        intenscale (float): Intensity scale factor recorded for context
            (matching the ``Reconstructor``'s/``Imager``'s convention).
            Defaults to 1.

    Attributes:
        recon, losses, times, imager, source, intenscale: As given.
        losses_avg (numpy.ndarray): Realization-averaged loss trace,
            ``mean(losses, axis=0)``.
        times_avg (float): Realization-averaged solve time,
            ``mean(times)``.
        ssim, rmse_pix, rmse_phy, mae_pix, mae_phy, bias_pix, bias_phy
            (numpy.ndarray): Per-realization, per-channel evaluation
            metrics of shape ``(num_realizations, 3)`` comparing
            ``recon`` to the true source -- structural similarity,
            RMSE/MAE/bias in pixel units, and RMSE/MAE/bias in physical
            units (km/s for velocity/width) -- populated by ``eval``.
        ssim_m, rmse_pix_m, rmse_phy_m, mae_pix_m, mae_phy_m
            (numpy.ndarray): Analogous metrics for the trivial
            "predict-the-spatial-mean" baseline (a constant map equal to
            the true source's per-channel spatial mean), populated by
            ``eval``, providing a naive reference point for the solver's
            performance.
    """
    def __init__(
            self,
            *,
            recon=None,
            losses=None,
            times=None,
            imager=None,
            source=None,
            intenscale=1
    ):
        """Store the reconstruction results/context and precompute the
        realization-averaged loss trace and solve time.

        Args:
            recon (numpy.ndarray): Stacked pixel-unit reconstructions,
                shape ``(num_realizations, 3, H, W)``.
            losses (numpy.ndarray): Stacked per-realization loss traces.
            times (numpy.ndarray): Per-realization solve times, in
                seconds.
            imager (Imager): Imager providing unit-conversion and
                forward-model context.
            source (Source): True source used as ground truth for
                comparison.
            intenscale (float): Recorded intensity scale factor. Defaults
                to 1.

        Returns:
            None: Initializes ``self.recon``, ``self.losses``,
            ``self.times``, ``self.imager``, ``self.source``,
            ``self.intenscale``, ``self.losses_avg``, and
            ``self.times_avg``; does not return a value (evaluation
            metrics are populated separately, by calling ``eval``).
        """
        self.recon = recon
        self.losses = losses
        self.times = times
        self.imager = imager
        self.source = source
        self.intenscale = intenscale
        self.losses_avg = np.mean(self.losses, axis=0)
        self.times_avg = np.mean(self.times)

    def plot(
            self,
            compare=False,
            index=0,
            title=''
    ):
        """Visualize one realization's reconstructed parameter maps,
        either alone (via ``Source.plot``) or side-by-side with the true
        source for direct comparison.

        Wraps ``self.recon[index]`` in a pixel-unit ``Source`` for
        plotting. If ``compare`` is False, simply delegates to
        ``Source.plot`` (a 1x3 panel of the reconstruction). If
        ``compare`` is True, instead builds a custom 2x3 grid: row 0
        shows the reconstructed intensity/velocity/width maps (with
        velocity and width labeled in pixel units), and row 1 shows the
        corresponding true maps from ``self.source.param3d`` -- enabling
        direct visual comparison of reconstruction vs. ground truth.

        Args:
            compare (bool): If True, plot a 2x3 grid comparing the
                reconstruction (row 0) against the true source (row 1);
                requires ``self.source`` to be set. If False, plot only
                the reconstruction via ``Source.plot``. Defaults to False.
            index (int): Index into ``self.recon`` selecting which
                realization's reconstruction to plot. Defaults to 0.
            title (str): Overall figure (sup)title. Defaults to ``''``.

        Returns:
            tuple[matplotlib.figure.Figure, numpy.ndarray]: ``(fig, ax)``,
            the created figure and its array of axes (3 axes from
            ``Source.plot`` when ``compare`` is False, or a ``(2, 3)``
            array of axes when ``compare`` is True). The figure is
            displayed interactively via ``plt.show()`` in the ``compare``
            path (and within ``Source.plot`` otherwise, unless the
            ``'agg'`` backend is active).

        Raises:
            AssertionError: If ``compare`` is True and ``self.source`` is
                ``None``.
        """
        sr = Source(
            param3d = self.recon[index],
            pix=True
        )
        if compare is True:
            assert self.source is not None, "Source is not given!"
            truth = self.source.param3d

            fig, ax = plt.subplots(2,3, figsize=(15,8))
            plt.suptitle(title)
            i0=ax[0,0].imshow(sr.inten, cmap='hot')
            ax[0,0].set_title('Intensity')
            fig.colorbar(i0, ax=ax[0,0])
            i0=ax[0,1].imshow(sr.vel, cmap='seismic')
            fig.colorbar(i0, ax=ax[0,1])
            ax[0,1].set_title('Velocity [pix]')
            i0=ax[0,2].imshow(sr.width, cmap='plasma')
            fig.colorbar(i0, ax=ax[0,2])
            ax[0,2].set_title('Linewidth [pix]')

            i0=ax[1,0].imshow(truth[0], cmap='hot')
            ax[1,0].set_title('True Intensity')
            fig.colorbar(i0, ax=ax[1,0])
            i0=ax[1,1].imshow(truth[1], cmap='seismic')
            fig.colorbar(i0, ax=ax[1,1])
            ax[1,1].set_title('True Velocity [pix]')
            i0=ax[1,2].imshow(truth[2], cmap='plasma')
            fig.colorbar(i0, ax=ax[1,2])
            ax[1,2].set_title('True Linewidth [pix]')

            plt.tight_layout()
            plt.show()
        else:
            fig, ax = sr.plot(title=title)
        
        return fig, ax


    def plot_loss(self):
        """Plot the realization-averaged solver loss trace
        (``self.losses_avg``) against iteration index, as a simple line
        plot with a grid, displayed interactively.

        Args:
            None

        Returns:
            None: Displays the figure interactively via ``plt.show()``;
            does not return the figure/axes.
        """
        plt.figure()
        plt.title('Loss vs Iter')
        plt.plot(self.losses_avg, linewidth=2)
        plt.grid(which='both', axis='both')
        plt.show()

    def eval(self):
        """Compute and store the full battery of pixel-/physical-unit
        evaluation metrics comparing every reconstruction realization in
        ``self.recon`` against both the true source and a trivial
        spatial-mean baseline.

        Builds a per-channel constant "spatial mean" baseline
        (``truth_pix_mean``, each channel filled with the true source's
        spatial mean over that channel) as a naive reference predictor,
        broadcasts both the true source and the mean baseline to match
        the number of realizations in ``self.recon``, and converts all
        three (true source, mean baseline, reconstructions) from pixel to
        physical units (km/s for velocity and width) via
        ``self.imager.frompix(..., width_unit='km/s', array=True)``. Then
        computes, for both the reconstruction-vs-truth and
        baseline-vs-truth comparisons and in both unit systems where
        applicable: SSIM (``compare_ssim``), RMSE
        (``sqrt(mean(diff**2))``), MAE (``mean(abs(diff))``), and bias
        (``mean(diff)``) -- each reduced over the spatial axes
        (``axis=(-1, -2)``) to yield one value per realization per
        channel.

        Args:
            None

        Returns:
            None: Populates the instance's evaluation-metric attributes
            -- ``ssim``, ``rmse_pix``, ``rmse_phy``, ``mae_pix``,
            ``mae_phy``, ``bias_pix``, ``bias_phy`` (reconstruction vs.
            truth) and ``ssim_m``, ``rmse_pix_m``, ``rmse_phy_m``,
            ``mae_pix_m``, ``mae_phy_m`` (spatial-mean baseline vs.
            truth), each of shape ``(num_realizations, 3)`` -- as
            described in the class docstring's ``Attributes`` section;
            does not return a value.
        """
        truth_pix = self.source.param3d
        truth_pix_mean = np.ones_like(truth_pix) * truth_pix.mean(axis=(1,2))[:,None,None]
        recon_pix = self.recon
        truth_pix = np.repeat(truth_pix[np.newaxis,:], len(recon_pix), axis=0)
        truth_pix_mean = np.repeat(truth_pix_mean[np.newaxis,:], len(recon_pix), axis=0)
        truth_phy = self.imager.frompix(truth_pix, width_unit='km/s', array=True)
        truth_phy_mean = self.imager.frompix(truth_pix_mean, width_unit='km/s', array=True)
        recon_phy = self.imager.frompix(recon_pix, width_unit='km/s', array=True)  

        self.ssim = compare_ssim(truth=truth_pix, estimate=recon_pix)
        self.rmse_pix = np.sqrt(np.mean((recon_pix-truth_pix)**2, axis=(-1,-2)))
        self.rmse_phy = np.sqrt(np.mean((recon_phy-truth_phy)**2, axis=(-1,-2)))
        self.mae_pix = np.mean(abs(recon_pix-truth_pix), axis=(-1,-2))
        self.mae_phy = np.mean(abs(recon_phy-truth_phy), axis=(-1,-2))
        self.bias_pix = np.mean(recon_pix-truth_pix, axis=(-1,-2))
        self.bias_phy = np.mean(recon_phy-truth_phy, axis=(-1,-2))
        self.ssim_m = compare_ssim(truth=truth_pix, estimate=truth_pix_mean)
        self.rmse_pix_m = np.sqrt(np.mean((truth_pix_mean-truth_pix)**2, axis=(-1,-2)))
        self.rmse_phy_m = np.sqrt(np.mean((truth_phy_mean-truth_phy)**2, axis=(-1,-2)))
        self.mae_pix_m = np.mean(abs(truth_pix_mean-truth_pix), axis=(-1,-2))
        self.mae_phy_m = np.mean(abs(truth_phy_mean-truth_phy), axis=(-1,-2))


def mart_fit_spectra_joblib(cube, tmplt, wave, errs=None, n_jobs=-1, component=0):
    """Fit a two-component Gaussian spectral model (via ``mpfit``, in
    parallel across detector rows) to a reconstructed 3D data cube --
    e.g. the mart tomographic reconstruction's spectral cube -- and
    convert the requested component's fitted parameters into physical
    intensity/velocity/width maps, mirroring the conversion logic of
    ``eistools.fit_spectra_joblib`` but operating on a plain
    ``(lambda, Y, X)`` array (with optional per-sample uncertainties)
    rather than an ``EISCube``.

    Transposes ``cube``/``errs``/``wave`` into the row-major
    ``(Y, X, lamdim)`` layout expected by ``_worker_fit_chunk``
    (broadcasting ``wave`` to every spatial pixel if it is given as a 1D
    array shared across the cube), builds uniform unit uncertainties when
    ``errs`` is ``None``, dispatches one fitting task per detector row to
    a ``joblib.Parallel(backend="loky")`` pool (reusing
    ``ssrecon.eistools._worker_fit_chunk``), then extracts ``component``'s
    peak/centroid/width parameters and converts them to physical units:
    intensity via the Gaussian-area formula
    ``sqrt(2*pi) * peak * width``, and velocity via the *absolute* Doppler
    formula ``c * (centroid - rest_wavelength) / rest_wavelength`` --
    deliberately bypassing ``eispac``'s orbital/thermal drift correction,
    since the synthetic mart cube has no such instrumental effects to
    correct for. Pixels whose fit ``status`` is non-positive have their
    intensity, velocity, and width forced to zero.

    Args:
        cube (numpy.ndarray): 3D spectral data cube of shape
            ``(lamdim, Y, X)`` to fit (e.g. a mart tomographic
            reconstruction's spectral cube).
        tmplt (eispac_template): EISPAC fit template providing
            ``.template`` (passed to ``mpfit`` via ``_worker_fit_chunk``)
            and ``.parinfo`` (whose entry at index
            ``component*3 + 1`` supplies the rest wavelength used for the
            velocity conversion).
        wave (numpy.ndarray): Wavelength grid for the cube -- either a 1D
            array of shape ``(lamdim,)`` shared by every spatial pixel
            (tiled internally to ``(Y, X, lamdim)``), or a per-pixel 3D
            array of shape ``(lamdim, Y, X)`` (transposed internally to
            match ``cube``'s layout).
        errs (numpy.ndarray, optional): Per-sample 1-sigma uncertainties
            of shape ``(lamdim, Y, X)``, transposed internally to match
            ``cube``'s layout. If ``None``, uniform unit uncertainties
            are assumed (every fit weighted equally). Defaults to
            ``None``.
        n_jobs (int): Number of worker processes passed to
            ``joblib.Parallel`` (one detector row per task). Defaults to
            -1 (use all available cores).
        component (int): Index of the Gaussian component (0-based) whose
            peak/centroid/width parameters are converted into the
            returned intensity/velocity/width maps. Defaults to 0 (the
            primary component).

    Returns:
        numpy.ndarray: ``param3d``, an array of shape ``(3, Y, X)``
        stacking the physical-unit ``(intensity, velocity, width)`` maps
        derived from ``component``'s fitted parameters -- intensity in
        the cube's native radiance units, velocity in km/s (computed via
        the absolute Doppler formula, without drift correction), and
        width in the cube's native wavelength units (Angstrom). Pixels
        where the fit did not converge (``status <= 0``) are set to zero.
    """
    from ssrecon.eistools import _worker_fit_chunk

    safe_data = np.transpose(cube, (1, 2, 0)).astype(np.float64)
    Y, X, lamdim = safe_data.shape
    
    if errs is None:
        safe_errs = np.ones_like(safe_data)
    else:
        safe_errs = np.transpose(errs, (1, 2, 0)).astype(np.float64)
        
    if wave.ndim == 1:
        safe_wave = np.tile(wave, (Y, X, 1)).astype(np.float64)
    else:
        safe_wave = np.transpose(wave, (1, 2, 0)).astype(np.float64)

    p_base = tmplt.parinfo
    t_base = tmplt.template
    
    tasks = []
    for y in range(Y):
        tasks.append((
            safe_wave[y, :, :], 
            safe_data[y, :, :], 
            safe_errs[y, :, :], 
            t_base, 
            copy.deepcopy(p_base), 
            7 # min_points
        ))

    results = Parallel(n_jobs=n_jobs, backend="loky", verbose=0)(
        delayed(_worker_fit_chunk)(t) for t in tasks
    )
    
    full_params = np.stack([r[0] for r in results])
    full_status = np.stack([r[2] for r in results])

    idx_peak = component * 3
    idx_cent = component * 3 + 1
    idx_width = component * 3 + 2

    raw_peak = full_params[:, :, idx_peak]
    raw_cent = full_params[:, :, idx_cent]
    raw_width = full_params[:, :, idx_width]

    intensity = np.sqrt(2 * np.pi) * raw_peak * raw_width
    rest_wave = p_base[idx_cent]['value'] 
    
    # Calculate absolute velocity to bypass eispac's orbital thermal drift correction
    velocity = 299792.458 * (raw_cent - rest_wave) / rest_wave

    bad_mask = (full_status <= 0)
    intensity[bad_mask] = 0
    velocity[bad_mask] = 0
    raw_width[bad_mask] = 0

    param3d = np.stack((intensity, velocity, raw_width))
    return param3d


def mart(
        meas=None,
        imager=None,
        psi=0.2,
        maxouter=5,
        maxinner=20,
        prior_weight=1.0,
        tmplt=None,
        n_jobs=-1,
        frac1=0.8555,
        frac2=0.0521,
        frac_bg=0.0924,
        cent1=195.11803,
        wid1=0.02907,
        cent2=195.17803,
        wid2=0.02907,
        bg_shape_norm=[0.04762] * 21,
        init_cube=None,
):
    """Reconstruct a 3D spectral data cube from slitless multi-order
    measurements via MART (Multiplicative Algebraic
    Reconstruction Technique), an iterative algebraic tomographic
    inversion, then fit two-component Gaussian spectral parameters to the
    recovered cube.

    Builds (or accepts via ``init_cube``) an initial 3D cube ``(L, M, N)``
    -- spectral dimension ``L=21`` x spatial dimensions ``(M, N)`` -- as
    the sum of two synthetic Gaussian spectral components (with relative
    intensity fractions ``frac1``/``frac2``, central wavelengths
    ``cent1``/``cent2``, and widths ``wid1``/``wid2``, converted to pixel
    units via ``imager.mid_wavelength``/``imager.dispersion_scale``) plus a
    background continuum shaped by ``bg_shape_norm`` and scaled by
    ``frac_bg``. Builds dense tomographic projection matrices
    (``tomomtx_gen``) for each of the imager's spectral orders (plus an
    ``'inf'`` "infinite projection" / column-summed-spectrum prior when
    ``prior_weight > 0``, used to regularize the otherwise underdetermined
    inversion -- weighted relative to the real measurements by
    ``prior_weight``). Iterates ``maxouter`` outer loops -- each applying a
    nonlinear contrast-sharpening step (``cube + cube**(1+psi)``,
    intensity-preserving) and a small smoothing convolution (separable
    Gaussian-like ``kernel``) -- around ``maxinner`` inner mart
    multiplicative-correction iterations that: project the current cube
    through each tomography matrix, compute per-projection chi-squared
    convergence statistics, derive multiplicative correction factors
    ``Cor_k = (mtx^T @ (meas/meas2)) / mapped`` for each unconverged
    projection (substituting a "Core-Copy Boundary Condition" fallback --
    the central spectral-row correction -- wherever the projection matrix's
    column-sum coverage ``mapped`` falls below 0.99, to keep
    poorly-constrained pixels' spectral shapes consistent), raises each to
    its projection's voting ``weight``, and multiplies the cube by the
    geometric mean of the unconverged corrections. After all outer
    iterations, rescales the converged cube to physical units (dividing by
    ``disp_scale`` and multiplying by ``imager.intenscale``), fits
    two-component Gaussian spectral parameters per spatial pixel via
    ``mart_fit_spectra_joblib``, and converts the fitted physical-unit
    parameters (wavelength, width in Angstroms) back to the pixel-unit
    convention used elsewhere in the codebase (Doppler velocity expressed
    as a pixel offset from ``imager.mid_wavelength``, width in dispersion
    pixels).

    Args:
        meas (numpy.ndarray, optional): 3D measurement array of shape
            ``(NK, M, N)`` (number of spectral orders x spatial
            dimensions). Ignored (and overwritten) if ``imager`` is given,
            in which case ``imager.meas3dar`` is used instead. Defaults to
            ``None``.
        imager (Imager, optional): An ``Imager`` instance supplying the
            measurements (``meas3dar``), spectral order list
            (``spectral_orders``), wavelength calibration
            (``mid_wavelength``, ``dispersion_scale``), and intensity
            scale (``intenscale``) used both for cube initialization and
            for converting the final fit back to pixel units. Defaults to
            ``None`` (in which case hardcoded fallback wavelength-grid
            constants are used and ``imager.intenscale``/``spectral_orders``
            must still be resolvable, i.e. an ``imager`` is effectively
            required for a full run).
        psi (float): Exponent offset for the per-outer-iteration nonlinear
            contrast-sharpening step ``cube + cube**(1+psi)`` (intensity
            renormalized to preserve the cube's total sum). Larger values
            sharpen spectral peaks more aggressively. Defaults to 0.2.
        maxouter (int): Number of outer iterations, each consisting of one
            contrast-sharpening + smoothing step followed by ``maxinner``
            mart correction iterations. Defaults to 5.
        maxinner (int): Number of inner mart multiplicative-correction
            iterations per outer iteration. Defaults to 20.
        prior_weight (float): Relative weight given to the synthetic
            "infinite projection" (column-summed spectrum) regularization
            prior in the multiplicative correction. If 0, the prior
            projection is omitted entirely (avoiding chi-squared
            divergence from an unconstrained prior weight); if positive,
            an extra ``'inf'`` projection/tomography-matrix is appended and
            weighted by this value relative to the real measurement
            projections (each implicitly weighted 1). Defaults to 1.0.
        tmplt (eispac.core.EISFitTemplate, optional): Two-component
            Gaussian-plus-background fit template forwarded to
            ``mart_fit_spectra_joblib``. If ``None``, an attempt is made
            to load it from ``TEMPLATE_FILEPATH`` via ``eispac``. Defaults
            to ``None``.
        n_jobs (int): Number of parallel worker processes forwarded to
            ``mart_fit_spectra_joblib`` for the per-pixel spectral
            fitting stage. Defaults to -1 (use all available cores).
        frac1 (float): Fraction of the order-0 (direct image) intensity
            assigned to the first Gaussian spectral component when
            synthesizing the initial cube. Defaults to 0.8555.
        frac2 (float): Fraction of the order-0 intensity assigned to the
            second Gaussian spectral component. Defaults to 0.0521.
        frac_bg (float): Fraction of the order-0 intensity assigned to the
            background continuum component. Defaults to 0.0924.
        cent1 (float): Rest-frame central wavelength (Angstroms) of the
            first synthetic Gaussian component, converted to a pixel-unit
            Doppler offset via ``(cent1 - mid_wave) / disp_scale`` for cube
            initialization. Defaults to 195.11803.
        wid1 (float): Spectral width (Angstroms) of the first synthetic
            Gaussian component, converted to dispersion pixels via
            ``wid1 / disp_scale``. Defaults to 0.02907.
        cent2 (float): Rest-frame central wavelength (Angstroms) of the
            second synthetic Gaussian component. Defaults to 195.17803.
        wid2 (float): Spectral width (Angstroms) of the second synthetic
            Gaussian component. Defaults to 0.02907.
        bg_shape_norm (list[float] or None): Normalized per-wavelength-bin
            shape of the background continuum (length ``L=21``), broadcast
            across the spatial dimensions and scaled by
            ``int0 * frac_bg`` to build the background cube component. If
            ``None``, falls back to a flat continuum (``np.ones(L) / L``).
            Defaults to ``[0.04762] * 21`` (approximately ``1/21``, i.e.
            flat).
        init_cube (numpy.ndarray, optional): A pre-built 3D cube of shape
            ``(L, M, N)`` to use as the mart initialization, bypassing
            the internal 3-component synthetic-cube construction entirely
            (used by ``mart_twostage`` to seed the second stage with a
            cube constrained by the first stage's velocity estimate).
            Defaults to ``None``.

    Returns:
        tuple[numpy.ndarray, numpy.ndarray]: A 2-tuple
        ``(recon, cube * disp_scale)`` where ``recon`` is the 3D array of
        shape ``(3, M, N)`` holding the fitted/converted Doppler velocity
        (pixel offset), spectral width (dispersion pixels), and intensity
        parameter maps (in the same pixel-unit convention as
        ``mart_fit_spectra_joblib``'s output, after the physical-to-pixel
        unit conversion at the end of the function), and ``cube *
        disp_scale`` is the converged, physical-unit-rescaled 3D spectral
        data cube of shape ``(L, M, N)`` produced by the mart iterations
        (re-multiplied by ``disp_scale`` to express it on the original
        measurement intensity scale).
    """
    if imager is not None:
        meas = imager.meas3dar.copy()
    NK, M, N = meas.shape
    L = 21

    if tmplt is None:
        template_filepath = TEMPLATE_FILEPATH
        import os
        if os.path.exists(template_filepath):
            import eispac
            tmplt = eispac.read_template(template_filepath)

    orders = imager.spectral_orders
    orders_list = list(orders)
    if prior_weight > 0:
        orders_list.append('inf')  # infinite projection (column-summed spectrum)

    meas_list = [meas[k] for k in range(NK)]
    
    int0 = meas[0].copy()
    
    if imager is not None:
        mid_wave = imager.mid_wavelength
        disp_scale = imager.dispersion_scale
    else:
        mid_wave = 195.119
        disp_scale = 0.022275
        
    vel1_pix_0 = (cent1 - mid_wave) / disp_scale
    wid1_pix_0 = wid1 / disp_scale
    
    vel2_pix_0 = (cent2 - mid_wave) / disp_scale
    wid2_pix_0 = wid2 / disp_scale

    if init_cube is not None:
        cube = init_cube.copy()  # skip 3-component initialization, use provided cube
    else:
        v1_0 = vel1_pix_0 * np.ones_like(int0)
        w1_0 = wid1_pix_0 * np.ones_like(int0)
        cube1 = datacube_generator(np.stack((int0 * frac1, v1_0, w1_0), axis=0), lamdim=L)

        v2_0 = vel2_pix_0 * np.ones_like(int0)
        w2_0 = wid2_pix_0 * np.ones_like(int0)
        cube2 = datacube_generator(np.stack((int0 * frac2, v2_0, w2_0), axis=0), lamdim=L)
        
        if bg_shape_norm is None:
            bg_shape_norm = np.ones(L) / L
        bg_cube = np.array(bg_shape_norm)[:, np.newaxis, np.newaxis] * (int0 * frac_bg)[np.newaxis, :, :]

        cube = cube1 + cube2 + bg_cube

    if prior_weight > 0:
        infprior = np.sum(cube, axis=1)  # column-summed spectrum (L x N)
        infprior = infprior / np.clip(infprior.sum(axis=0), 1e-12, None) * meas[0].sum(axis=0)
        meas_list.append(infprior)
    # when prior_weight=0, skip inf-prior entirely to avoid diverging chi

    num_projs = len(meas_list)
    
    weights = np.ones(num_projs)
    if prior_weight > 0:
        weights[-1] = prior_weight

    mtx_list = []
    for order in orders_list:
        mtx_list.append(tomomtx_gen((L, M), orders=[order]))

    mapped_list = []
    mtx_s_list = []
    for k in range(num_projs):
        mapped = mtx_list[k].T @ np.ones((mtx_list[k].shape[0], 1))
        mapped_list.append(mapped)
        mtx_s_list.append((mapped < 0.99).flatten())

    k0 = np.array([0.25, 0.5, 0.25])
    k1 = np.outer(k0,k0)
    kernel = k0[None,None] * k1[:,:,None]

    for i in range(maxouter):
        print('Outer Iter: {}/{}'.format(i+1,maxouter))
        cube = (cube + cube**(1+psi))*np.sum(cube)/np.sum(cube + cube**(1+psi))
        cube = convolve(cube, kernel, mode='reflect')
        for j in range(maxinner):
            cube_flat = cube.reshape(L*M, N)
            
            meas2_list = []
            for k in range(num_projs):
                meas2_list.append(mtx_list[k] @ cube_flat)
                
            chi_list = []
            for k in range(num_projs):
                chi_list.append(np.mean(((meas_list[k]-meas2_list[k])**2)/(meas_list[k]+1e-7)))
            chi = np.array(chi_list)
            unconverged = chi > 1e-10
            if np.sum(unconverged) == 0:
                continue
            
            Cor_list = []
            active_count = 0.0
                
            for k in range(num_projs):
                # cor_k = (meas_list[k]/(meas2_list[k]+1e-5))**(2/(num_projs))
                cor_k = meas_list[k]/(meas2_list[k]+1e-2)
                
                Cor_k_flat = (mtx_list[k].T @ cor_k) / (mapped_list[k] + 1e-2)
                Cor_k = Cor_k_flat.reshape(L, M, N)
                
                missing_mask = mtx_s_list[k].reshape(L, M, 1)
                
                # Core-Copy Boundary Condition: Ensure uniform spectral shape scaling
                fallback = Cor_k[L//2, :, :][None, :, :]
                Cor_k = np.where(missing_mask, fallback, Cor_k)
                
                # Apply the voting weight
                Cor_k = Cor_k ** weights[k]
                Cor_list.append(Cor_k)
                
                if unconverged[k]:
                    active_count += weights[k]
            
            Cor = np.stack(Cor_list, axis=0)
            Corr = np.prod(Cor[unconverged], axis=0) ** (1.0 / max(active_count, 1.0))
            cube *= Corr
                
        print(f'chi:{np.mean(chi)}')
        
    wave_cen = imager.mid_wavelength if imager is not None else 195.119
    disp_scale = imager.dispersion_scale if imager is not None else 0.022275
    wave = wave_cen + disp_scale * (np.arange(L) - L // 2)
    cube = cube / disp_scale * imager.intenscale
    
    recon = mart_fit_spectra_joblib(cube, tmplt, wave=wave, n_jobs=n_jobs)
    
    # convert physical units (km/s, Angstroms) back to pixel units to match original format
    SPEED_OF_LIGHT = 299792.458
    recon[0] /= imager.intenscale
    rest_wave = tmplt.parinfo[1]['value']
    actual_wave = rest_wave * (1 + recon[1] / SPEED_OF_LIGHT)
    recon[1] = (actual_wave - wave_cen) / disp_scale
    recon[2] = recon[2] / disp_scale

    return recon , cube * disp_scale

def mart_twostage(
        imager=None,
        psi=0.2,
        maxouter=5,
        maxinner=20,
        prior_weight=1.0,
        tmplt=None,
        n_jobs=-1,
        frac1=0.8555,
        frac2=0.0521,
        frac_bg=0.0924,
        cent1=195.11803,
        wid1=0.02907,
        cent2=195.17803,
        wid2=0.02907,
        bg_shape_norm=[0.04762] * 21,
        **kwargs,
):
    """Two-stage variant of ``mart`` that first reconstructs without the
    "infinite projection" prior to obtain a reliable Doppler-velocity
    estimate, then re-runs ``mart`` with the prior enabled, seeded with
    an ``init_cube`` constructed from that first-stage velocity map (so the
    width/intensity reconstruction in the second stage is constrained by a
    physically consistent velocity structure).

    If ``prior_weight == 0``, the two-stage strategy provides no benefit
    (there is no prior to stabilize against), so this simply delegates to a
    single ``mart`` call with the given parameters and returns its
    result directly.

    Otherwise: Stage 1 runs ``mart`` with ``prior_weight=0`` and doubled
    iteration counts (``2*maxouter``, ``2*maxinner``) to obtain a
    high-quality velocity map ``recon1[1]`` (in pixel units) without the
    inf-prior's influence. A 3-component ``init_cube`` is then synthesized
    for Stage 2: the first Gaussian component reuses the Stage-1 velocity
    map ``recon1[1]`` directly (``v1_0``) with width fixed to
    ``wid1 / disp_scale``; the second component's velocity is offset from
    the first by the fixed wavelength separation ``(cent2 - cent1) /
    disp_scale`` (``v2_0 = v1_0 + vel2_offset``, preserving the two
    components' relative spacing while inheriting the spatially-varying
    velocity structure) with width fixed to ``wid1 / disp_scale``; and a
    background continuum component is built from ``bg_shape_norm`` scaled
    by ``int0 * frac_bg``, matching ``mart``'s own background
    construction. Stage 2 then runs ``mart`` with the original
    (non-doubled) iteration counts, ``prior_weight`` enabled, and this
    velocity-constrained ``init_cube`` (which causes ``mart`` to skip its
    own internal cube initialization).

    Args:
        imager (Imager, optional): An ``Imager`` instance supplying
            measurements, wavelength calibration, and intensity scale;
            forwarded to both ``mart`` stages. See ``mart`` for
            details. Defaults to ``None``.
        psi (float): Contrast-sharpening exponent offset, forwarded to
            both ``mart`` stages (Stage 1 uses the same value with
            doubled iteration counts). Defaults to 0.2.
        maxouter (int): Number of outer mart iterations for Stage 2 (and
            half the count used for Stage 1, which runs ``2*maxouter``).
            Defaults to 5.
        maxinner (int): Number of inner mart iterations for Stage 2 (and
            half the count used for Stage 1, which runs ``2*maxinner``).
            Defaults to 20.
        prior_weight (float): Weight of the "infinite projection" prior
            used in Stage 2 (and in the single-stage fallback path when
            this is 0). Stage 1 always runs with ``prior_weight=0``
            regardless of this value. Defaults to 1.0.
        tmplt (eispac.core.EISFitTemplate, optional): Two-component
            Gaussian fit template forwarded to both ``mart`` stages
            (and ultimately to ``mart_fit_spectra_joblib``). Defaults to
            ``None``.
        n_jobs (int): Number of parallel worker processes forwarded to
            both ``mart`` stages' spectral-fitting calls. Defaults to
            -1.
        frac1 (float): Intensity fraction of the first synthetic Gaussian
            component, used both for Stage 1's internal cube
            initialization (via ``mart``) and for building Stage 2's
            ``init_cube``. Defaults to 0.8555.
        frac2 (float): Intensity fraction of the second synthetic Gaussian
            component, used analogously to ``frac1``. Defaults to 0.0521.
        frac_bg (float): Intensity fraction of the background continuum
            component, used analogously to ``frac1``. Defaults to 0.0924.
        cent1 (float): Rest-frame central wavelength (Angstroms) of the
            first Gaussian component; also used (together with ``cent2``)
            to compute the fixed velocity offset ``vel2_offset`` between
            the two components when building Stage 2's ``init_cube``.
            Defaults to 195.11803.
        wid1 (float): Spectral width (Angstroms) of the first Gaussian
            component; also supplies the fixed pixel-unit width
            (``wid1 / disp_scale``) used for both components in Stage 2's
            ``init_cube``. Defaults to 0.02907.
        cent2 (float): Rest-frame central wavelength (Angstroms) of the
            second Gaussian component; see ``cent1``. Defaults to
            195.17803.
        wid2 (float): Spectral width (Angstroms) of the second Gaussian
            component. Note this value is forwarded to ``mart`` calls
            but, unlike ``wid1``, is not itself used when constructing
            Stage 2's ``init_cube`` (which reuses ``wid1``'s pixel width
            for both components). Defaults to 0.02907.
        bg_shape_norm (list[float] or None): Normalized per-wavelength-bin
            background continuum shape, forwarded to both ``mart``
            stages and reused directly when building Stage 2's
            ``init_cube`` background component. Defaults to
            ``[0.04762] * 21``.
        **kwargs: Additional keyword arguments accepted for interface
            compatibility but not used (e.g. allows this function to be
            called interchangeably with solvers that accept extra
            configuration that ``mart_twostage`` itself ignores).

    Returns:
        tuple[numpy.ndarray, numpy.ndarray]: A 2-tuple ``(recon, cube)``
        with the same structure as ``mart``'s return value -- the fitted
        ``(3, M, N)`` parameter-map reconstruction and the converged,
        physical-unit-rescaled spectral data cube -- taken from whichever
        ``mart`` call produced the final result (the single-stage
        fallback when ``prior_weight == 0``, or Stage 2 otherwise).
    """
    # Stage 1: pw=0 (no inf-prior) for better velocity, doubled iterations
    # Stage 2: pw=1 with init_cube built from stage-1 velocity for width constraint
    # Falls through to single-stage mart if prior_weight=0
    if prior_weight == 0:
        return mart(
            imager=imager, psi=psi, maxouter=maxouter, maxinner=maxinner,
            prior_weight=0, tmplt=tmplt, n_jobs=n_jobs,
            frac1=frac1, frac2=frac2, frac_bg=frac_bg,
            cent1=cent1, wid1=wid1, cent2=cent2, wid2=wid2,
            bg_shape_norm=bg_shape_norm,
        )

    recon1, _ = mart(
        imager=imager, psi=psi, maxouter=2*maxouter, maxinner=2*maxinner,
        prior_weight=0, tmplt=tmplt, n_jobs=n_jobs,
        frac1=frac1, frac2=frac2, frac_bg=frac_bg,
        cent1=cent1, wid1=wid1, cent2=cent2, wid2=wid2,
        bg_shape_norm=bg_shape_norm,
    )  # stage 1: pw=0, doubled iterations for better velocity

    # build 3-component init_cube using stage-1 velocity map
    if imager is not None:
        disp_scale = imager.dispersion_scale
        int0 = imager.meas3dar[0].copy()
    else:
        disp_scale = 0.022275
        int0 = np.zeros((64, 64))

    L = 21
    vel2_offset = (cent2 - cent1) / disp_scale
    wid_pix = wid1 / disp_scale

    v1_0 = recon1[1]
    w1_0 = wid_pix * np.ones_like(int0)
    cube1 = datacube_generator(np.stack((int0 * frac1, v1_0, w1_0), axis=0), lamdim=L)

    v2_0 = v1_0 + vel2_offset
    w2_0 = wid_pix * np.ones_like(int0)
    cube2 = datacube_generator(np.stack((int0 * frac2, v2_0, w2_0), axis=0), lamdim=L)

    if bg_shape_norm is None:
        bg_shape_norm = np.ones(L) / L
    bg_cube = np.array(bg_shape_norm)[:, np.newaxis, np.newaxis] * (int0 * frac_bg)[np.newaxis, :, :]
    init_cube = cube1 + cube2 + bg_cube

    recon2, cube = mart(
        imager=imager, psi=psi, maxouter=maxouter, maxinner=maxinner,
        prior_weight=prior_weight, tmplt=tmplt, n_jobs=n_jobs,
        init_cube=init_cube,
        cent1=cent1, wid1=wid1, cent2=cent2, wid2=wid2,
        bg_shape_norm=bg_shape_norm,
    )  # stage 2: pw=1 with inf-prior, constrained by stage-1 velocity init
    return recon2, cube


def nn_solver(
        imager=None,
        model_path='2023_01_19__17_18_44_NF_64_BS_4_LR_0.0002_EP_200_KSIZE_(3, 1)_MSE_LOSS_ADAM_all_dbsnr_35_dssize_full'
):
    """Reconstruct parameter maps from an imager's measurements using a
    pretrained end-to-end neural-network solver (a ``UNet`` loaded via
    ``net_loader``), as a learned-solver alternative to the iterative
    mart/MAP solvers (``mart``, ``mart_twostage``, ``map1d``).

    Locates the trained-model directory matching ``model_path`` under
    ``MODELS_DIR`` (via glob pattern ``*<model_path>*``), loads its
    normalization statistics (``load_model_stats``) and weights
    (``net_loader``), puts the network in evaluation mode, normalizes the
    imager's measurements (scaled by ``imager.intenscale`` if present) into
    the network's input domain (``unet_meas_transform``), runs inference
    (``predict``), denormalizes the network's output back into physical
    units (``param_inv_transform``, with ``w_kms=False`` so the line width
    remains in its native unit), and finally converts the physical-unit
    parameter maps into the pixel-unit convention used elsewhere in the
    codebase via ``imager.topix(Source(param3d=recon, pix=False)).param3d``.

    Args:
        imager (Imager, optional): An ``Imager`` instance supplying the
            measurement array (``meas3dar``), optional intensity scale
            (``intenscale``, defaulting to 1 if absent), and the
            physical-to-pixel unit conversion (``topix``) applied to the
            network's output. Defaults to ``None`` (in which case
            ``imager.meas3dar``/``imager.topix`` access will fail --
            an ``imager`` is effectively required).
        model_path (str): A (sub)string used to glob-match the trained
            model's directory name under ``MODELS_DIR`` (the directory
            name encodes the training configuration -- architecture,
            batch size, learning rate, epochs, kernel size, loss,
            optimizer, reconstruction mode, noise level, dataset size,
            etc.). Defaults to a specific pretrained all-channel model
            directory name
            (``'2023_01_19__17_18_44_NF_64_BS_4_LR_0.0002_EP_200_KSIZE_
            (3, 1)_MSE_LOSS_ADAM_all_dbsnr_35_dssize_full'``).

    Returns:
        tuple[numpy.ndarray, list]: A 2-tuple ``(recon, [])`` where
        ``recon`` is the 3D array of shape ``(3, H, W)`` holding the
        network's reconstructed intensity/velocity/width parameter maps,
        converted to pixel units via ``imager.topix``, and the second
        element is an empty list (a placeholder kept for interface
        compatibility with solvers that also return per-iteration loss
        histories, e.g. ``map1d``).
    """
    foldpath = glob.glob(os.path.join(MODELS_DIR, '*'+model_path+'*'))[0]+'/'
    stats = load_model_stats(foldpath)
    net = net_loader(foldpath)
    net.eval()
    intenscale = getattr(imager, 'intenscale', 1)
    meas_norm = unet_meas_transform(imager.meas3dar.copy() * intenscale, stats=stats)
    recon_norm = predict(net, meas_norm)
    recon = param_inv_transform(recon_norm, w_kms=False, stats=stats)
    recon = imager.topix(Source(param3d=recon, pix=False)).param3d
    return recon, []


def _worker_map1d(x0, meas_slice, mask_slice, lam_i, lam_v, lam_w,
                       pixelated, spectral_orders, OPTIMIZER, maxiter, DATA_FIDELITY,
                       bg_proj_matrix, ratio_i2, ratio_bkg, lamdim=21):
    """Per-column worker for ``map1d``: solve a 1D (single-spatial-column)
    maximum-a-posteriori (MAP) optimization that jointly recovers two
    Gaussian spectral components plus a background continuum, by
    minimizing a regularized data-fidelity objective with
    ``scipy.optimize.minimize``.

    Designed to be dispatched in parallel (one call per detector column)
    by ``joblib.Parallel``/``delayed`` from ``map1d``. Defines two nested
    helper functions, ``_tomo_proj`` (forward-simulates measurements for a
    single Gaussian component's parameter maps via
    ``datacube_generator``/``forward_op_tomo_3d``) and ``obj_ls_local``
    (the full 7-parameter-group objective combining data fidelity and
    smoothness regularization), then runs ``scipy.optimize.minimize`` from
    the initial guess ``x0`` and returns the optimized parameter vector.

    Args:
        x0 (numpy.ndarray): Flattened initial guess for the 7 stacked
            parameter maps -- ``(int1, vel1, wid1, int2, vel2, wid2,
            bkg)``, each of shape ``(aa,)`` along the column -- i.e. a 1D
            array of length ``7 * aa`` produced by
            ``np.stack(..., axis=0).flatten()``.
        meas_slice (numpy.ndarray): The measurement data restricted to
            this spatial column, of shape ``(NK, aa, 1)`` (number of
            spectral orders x along-slit dimension x single-column
            cross-slit dimension), passed through to ``obj_ls_local`` as
            ``meas``.
        mask_slice (numpy.ndarray): The valid-pixel mask restricted to
            this column, of shape ``(aa, 1)``, passed through to
            ``obj_ls_local`` as ``mask`` and used to zero out
            invalid-region contributions to the intensity/background
            components before forward projection.
        lam_i (float): Regularization weight for the first component's
            (and, scaled, the background's) along-slit intensity
            smoothness penalty (squared first differences). Forwarded to
            ``obj_ls_local``.
        lam_v (float): Regularization weight for the along-slit Doppler
            velocity smoothness penalty (applied to both Gaussian
            components). Forwarded to ``obj_ls_local``.
        lam_w (float): Regularization weight for the along-slit spectral
            line-width smoothness penalty (applied to both Gaussian
            components). Forwarded to ``obj_ls_local``.
        pixelated (bool): Whether the forward simulation in ``_tomo_proj``
            should use pixel-integrated (``True``) or impulse-sampled
            (``False``) Gaussian spectral profiles, forwarded to
            ``datacube_generator``.
        spectral_orders (list): The diffraction orders to forward-project
            through in ``_tomo_proj`` (forwarded to
            ``forward_op_tomo_3d``).
        OPTIMIZER (str): Name of the optimization algorithm passed as the
            ``method`` argument to ``scipy.optimize.minimize`` (e.g.
            ``'L-BFGS-B'``).
        maxiter (int): Maximum number of optimizer iterations, passed via
            ``options={'maxiter': maxiter}``.
        DATA_FIDELITY (str): Selects the data-fidelity term computed
            inside ``obj_ls_local`` -- ``'L2'`` for sum-of-squared-residual
            or ``'L1'`` for sum-of-absolute-residual.
        bg_proj_matrix (numpy.ndarray): Precomputed dense forward-projection
            matrix/tensor for the background continuum component (built in
            ``map1d`` via ``forward_op_tomo_3d`` on a per-wavelength-bin
            identity-shaped cube), applied to the masked background map
            inside ``obj_ls_local`` via ``np.einsum('oij,jk->oik', ...)``.
        ratio_i2 (float): Multiplicative scale factor (derived from the
            ratio of nominal component intensity fractions, squared)
            applied to the second Gaussian component's intensity
            smoothness regularization weight (``lam_i * ratio_i2``) to
            balance regularization strength against its smaller nominal
            amplitude.
        ratio_bkg (float): Analogous scale factor (additionally boosted by
            100x for an "extra strong spatial lock") applied to the
            background's intensity smoothness regularization weight
            (``lam_i * ratio_bkg``).
        lamdim (int): Number of spectral (wavelength-bin) samples ``L``
            used both for reshaping ``x0``/``x`` into ``(7, aa, bb)``
            parameter-map stacks and as ``lamdim`` in ``_tomo_proj``'s
            ``datacube_generator`` call. Defaults to 21.

    Returns:
        numpy.ndarray: The flattened, optimized parameter vector
        ``res.x`` of length ``7 * aa`` (same layout as ``x0``), as
        returned by ``scipy.optimize.minimize`` -- to be reshaped and
        assembled across columns by the caller (``map1d``).
    """

    def _tomo_proj(intensity, doppler, linewidth, mask):
        """Forward-simulate multi-order slitless measurements for a single
        Gaussian spectral component's parameter maps, masking the
        intensity map before synthesis.

        Stacks the (mask-multiplied) ``intensity``, ``doppler``, and
        ``linewidth`` maps into a 3-channel parameter array, synthesizes
        the corresponding 3D spectral data cube via
        ``datacube_generator`` (using the enclosing call's ``pixelated``
        and ``lamdim`` settings), and forward-projects it through the
        tomographic operator ``forward_op_tomo_3d`` for the enclosing
        call's ``spectral_orders``.

        Args:
            intensity (numpy.ndarray): 2D intensity map for this spectral
                component, of shape matching ``mask`` (e.g. ``(aa, bb)``
                or a single-column slice ``(aa, 1)``).
            doppler (numpy.ndarray): 2D Doppler-velocity map (pixel
                units) for this component, same shape as ``intensity``.
            linewidth (numpy.ndarray): 2D spectral line-width map (pixel
                units) for this component, same shape as ``intensity``.
            mask (numpy.ndarray): Valid-pixel mask, broadcast-multiplied
                with ``intensity`` before cube synthesis to zero out
                invalid-region contributions.

        Returns:
            numpy.ndarray: The simulated multi-order measurement array
            for this component, of shape ``(len(spectral_orders),) +
            intensity.shape`` -- the output of ``forward_op_tomo_3d``
            applied to the synthesized spectral data cube.
        """
        dc = datacube_generator(
            np.stack([intensity * mask, doppler, linewidth]),
            pixelated=pixelated, lamdim=lamdim
        )
        return forward_op_tomo_3d(dc, orders=spectral_orders)

    def obj_ls_local(x, meas, mask, lam_i, lam_v, lam_w):
        """Compute the regularized MAP objective value for a candidate
        7-parameter-group solution: forward-simulate the two Gaussian
        components plus background, sum a data-fidelity term (L1 or L2
        residual against ``meas``) and along-slit smoothness
        regularization penalties (squared first differences) for every
        parameter map.

        Reshapes the flat parameter vector ``x`` into 7 stacked 2D maps
        ``(int1, vel1, wid1, int2, vel2, wid2, bkg)``, forward-projects
        the first and second Gaussian components via ``_tomo_proj`` and
        the (mask-multiplied) background via ``bg_proj_matrix``, sums
        these three simulated contributions and differences the result
        against ``meas`` to obtain the residual ``diff``, computes the
        total along-slit smoothness regularization (``np.diff(..., axis=0)
        ** 2`` summed for every one of the 7 parameter maps, with
        component-2 and background intensity terms additionally scaled by
        ``ratio_i2``/``ratio_bkg`` from the enclosing call), and returns
        the data-fidelity term (``sum(diff**2)`` for ``'L2'`` or
        ``sum(abs(diff))`` for ``'L1'``, selected by the enclosing call's
        ``DATA_FIDELITY``) plus the total regularization.

        Args:
            x (numpy.ndarray): Flattened candidate parameter vector of
                length ``7 * aa * bb``, reshaped internally to ``(7, aa,
                bb)`` as ``(int1, vel1, wid1, int2, vel2, wid2, bkg)``.
            meas (numpy.ndarray): Measurement array of shape ``(NK, aa,
                bb)`` (or a single-column slice with ``bb=1``) that the
                forward-simulated total is compared against.
            mask (numpy.ndarray): Valid-pixel mask of shape ``(aa, bb)``
                (or ``(aa, 1)``), applied to the intensity and background
                maps before forward projection.
            lam_i (float): Base intensity-smoothness regularization
                weight (for the first component; scaled by ``ratio_i2``/
                ``ratio_bkg`` for the second component/background).
            lam_v (float): Doppler-velocity smoothness regularization
                weight, applied identically to both Gaussian components.
            lam_w (float): Line-width smoothness regularization weight,
                applied identically to both Gaussian components.

        Returns:
            float or numpy.ndarray: The scalar total objective value --
            the sum of the data-fidelity term (selected by the enclosing
            call's ``DATA_FIDELITY``, ``'L2'`` or ``'L1'``) and the total
            along-slit smoothness regularization across all 7 parameter
            maps -- to be minimized by ``scipy.optimize.minimize``.
        """
        aa, bb = meas.shape[1:]

        int1, vel1, wid1, int2, vel2, wid2, bkg = np.reshape(x, (7,aa,bb))

        proj1 = _tomo_proj(int1, vel1, wid1, mask)

        proj2 = _tomo_proj(int2, vel2, wid2, mask)
        
        # Mask the background parameter before projecting to respect valid spatial bounds
        proj_bg = np.einsum('oij,jk->oik', bg_proj_matrix, bkg * mask)
        
        diff = (proj1 + proj2 + proj_bg) - meas
        
        regu = (
            lam_v*np.sum(np.diff(vel1, axis=0)**2) + 
            lam_w*np.sum(np.diff(wid1, axis=0)**2) +
            lam_i*np.sum(np.diff(int1, axis=0)**2) +
            
            lam_v*np.sum(np.diff(vel2, axis=0)**2) + 
            lam_w*np.sum(np.diff(wid2, axis=0)**2) +
            (lam_i * ratio_i2)*np.sum(np.diff(int2, axis=0)**2) +
            
            (lam_i * ratio_bkg)*np.sum(np.diff(bkg, axis=0)**2)
        )

        if DATA_FIDELITY == 'L2':
            return np.sum(diff**2) + regu
        elif DATA_FIDELITY == 'L1':
            return np.sum(abs(diff)) + regu

    res = minimize(
        obj_ls_local, 
        x0, 
        args=(meas_slice, mask_slice, lam_i, lam_v, lam_w), 
        method=OPTIMIZER,
        options={'disp':False, 'maxiter':maxiter}
    )
    return res.x

def map1d(
    imager=None,
    OPTIMIZER='L-BFGS-B',
    DATA_FIDELITY='L2',
    lam_i=5e2,
    lam_v=5e2,
    lam_w=1e0,
    maxiter=10000,
    n_jobs=-1,
    frac1=0.8620,
    frac2=0.0521,
    frac_bg=0.0860,
    cent1=195.11723,
    wid1=0.02981,
    cent2=195.17723,
    wid2=0.02981,
    bg_shape_norm=[0.04762] * 21,
    return_full=False
    ):
    """Reconstruct parameter maps via per-column maximum-a-posteriori
    (MAP) optimization: independently solve a regularized 7-parameter-group
    inverse problem for each spatial column of the slit, in parallel, then
    assemble the per-column solutions into full 2D parameter maps.

    For each detector column ``i`` (0 to ``bb-1``), builds an initial
    7-parameter-group guess ``x0`` -- two Gaussian components' intensity,
    Doppler velocity, and line width (initialized from fixed fractions
    ``frac1``/``frac2`` of the order-0 intensity and from
    ``cent1``/``cent2``/``wid1``/``wid2`` converted to pixel units via
    ``imager.mid_wavelength``/``imager.dispersion_scale``), plus a
    background continuum (initialized from ``frac_bg``) -- and dispatches a
    ``_worker_map1d`` task that minimizes the regularized data-fidelity
    objective ``obj_ls_local`` for that column via
    ``scipy.optimize.minimize`` (method ``OPTIMIZER``, up to ``maxiter``
    iterations, fidelity term ``DATA_FIDELITY``, smoothness regularization
    weights ``lam_i``/``lam_v``/``lam_w``). All ``bb`` column tasks are run
    in parallel via ``joblib.Parallel``/``delayed`` with ``n_jobs`` workers.
    Also precomputes a dense background forward-projection matrix
    (``bg_proj_matrix``, via ``forward_op_tomo_3d`` on a per-wavelength-bin
    identity-shaped cube weighted by ``bg_shape_norm``) and dynamic
    intensity-regularization scale factors (``ratio_i2``, ``ratio_bkg``)
    that keep the optimization well-conditioned across components/
    background of differing nominal amplitude, both shared across all
    column tasks. Finally reshapes and stacks each column's optimized
    7-parameter vector back into 2D maps and selects either the full
    7-component output or just the first 3 (the primary
    intensity/velocity/width reconstruction), depending on ``return_full``.

    Args:
        imager (Imager, optional): An ``Imager`` instance supplying the
            measurement array (``imager.meas3dar``), valid-pixel mask
            (``imager.mask``, defaulting to an all-ones mask if ``None``),
            wavelength calibration (``mid_wavelength``,
            ``dispersion_scale``, with fallback to
            ``imager.srpix.rest_wavelength`` or a hardcoded constant for
            ``rest_wave``), spectral orders (``spectral_orders``), and
            pixelation flag (``pixelated``). Defaults to ``None`` (in
            which case attribute access on ``imager`` will fail -- an
            ``imager`` is effectively required).
        OPTIMIZER (str): Name of the optimization algorithm passed to
            ``scipy.optimize.minimize`` (forwarded to every
            ``_worker_map1d`` call). Defaults to ``'L-BFGS-B'``.
        DATA_FIDELITY (str): Selects the data-fidelity term in the
            per-column objective -- ``'L2'`` (sum of squared residuals) or
            ``'L1'`` (sum of absolute residuals). Defaults to ``'L2'``.
        lam_i (float): Base along-slit intensity-smoothness regularization
            weight for the first Gaussian component (scaled by
            ``ratio_i2``/``ratio_bkg`` for the second component and
            background respectively). Defaults to ``5e2``.
        lam_v (float): Along-slit Doppler-velocity smoothness
            regularization weight, applied to both Gaussian components.
            Defaults to ``5e2``.
        lam_w (float): Along-slit line-width smoothness regularization
            weight, applied to both Gaussian components. Defaults to
            ``1e0``.
        maxiter (int): Maximum number of optimizer iterations per column,
            forwarded to ``scipy.optimize.minimize`` via
            ``options={'maxiter': maxiter}``. Defaults to 10000.
        n_jobs (int): Number of parallel worker processes used by
            ``joblib.Parallel`` to solve the ``bb`` independent per-column
            optimization problems. Defaults to -1 (use all available
            cores).
        frac1 (float): Fraction of the order-0 (direct image) intensity
            used to initialize the first Gaussian component's intensity
            map ``int1_0``. Defaults to 0.8620.
        frac2 (float): Fraction of the order-0 intensity used to
            initialize the second Gaussian component's intensity map
            ``int2_0``. Defaults to 0.0521.
        frac_bg (float): Fraction of the order-0 intensity used to
            initialize the background continuum map ``bkg_0``. Defaults
            to 0.0860.
        cent1 (float): Rest-frame central wavelength (Angstroms) of the
            first Gaussian component, converted to a pixel-unit Doppler
            offset via ``(cent1 - mid_wave) / disp_scale`` for the initial
            guess ``v1_0``. Defaults to 195.11723.
        wid1 (float): Spectral width (Angstroms) of the first Gaussian
            component, converted to dispersion pixels via ``wid1 /
            disp_scale`` for the initial guess ``w1_0``. Defaults to
            0.02981.
        cent2 (float): Rest-frame central wavelength (Angstroms) of the
            second Gaussian component; analogous to ``cent1`` for ``v2_0``.
            Defaults to 195.17723.
        wid2 (float): Spectral width (Angstroms) of the second Gaussian
            component; analogous to ``wid1`` for ``w2_0``. Defaults to
            0.02981.
        bg_shape_norm (list[float] or None): Normalized per-wavelength-bin
            background continuum shape (length matching ``lamdim``,
            forwarded to ``_worker_map1d`` as ``len(bg_shape_norm)``),
            used both to initialize ``bkg_0``'s spectral weighting (via
            ``bg_proj_matrix``) and as the background forward-projection
            kernel shared by every column task. If ``None``, falls back to
            a flat continuum (``np.ones(21) / 21.0``). Defaults to
            ``[0.04762] * 21``.
        return_full (bool): If True, returns all 7 optimized parameter
            maps per pixel (``int1, vel1, wid1, int2, vel2, wid2, bkg``);
            if False, returns only the first 3 (``int1, vel1, wid1`` --
            the primary intensity/velocity/width reconstruction expected
            by callers comparing against ground truth). Defaults to
            False.

    Returns:
        tuple[numpy.ndarray, list]: A 2-tuple ``(rec, losses)`` where
        ``rec`` is the assembled reconstruction array of shape ``(n_out,
        aa, bb)`` (``n_out = 7`` if ``return_full`` else ``3``), built by
        reshaping each column's optimized parameter vector back to ``(7,
        aa)`` and keeping its first ``n_out`` rows, and ``losses`` is an
        always-empty list (a placeholder kept for interface compatibility
        with other solvers that report per-iteration loss histories; this
        solver does not currently populate it).
    """

    meas = imager.meas3dar.copy()
    mask = imager.mask
    if mask is None:
        mask = np.ones_like(meas[0])
    aa, bb = meas[0].shape

    rest_wave = imager.srpix.rest_wavelength if hasattr(imager, 'srpix') else 195.117937907451
    mid_wave = imager.mid_wavelength if imager is not None else 195.119
    disp_scale = imager.dispersion_scale if imager is not None else 0.022275
    
    if bg_shape_norm is None:
        # Fallback to a flat continuum if no optimal shape is provided
        bg_shape_norm = np.ones(21) / 21.0
    else:
        bg_shape_norm = np.array(bg_shape_norm)
    
    I = np.eye(aa)
    bg_cube = bg_shape_norm[:, np.newaxis, np.newaxis] * I[np.newaxis, :, :]
    bg_proj_matrix = forward_op_tomo_3d(bg_cube, orders=imager.spectral_orders)
    
    # Scale intensity regularizations dynamically to keep optimization well-conditioned
    ratio_i2 = (frac1 / max(frac2, 1e-6))**2
    ratio_bkg = (frac1 / max(frac_bg, 1e-6))**2 * 100.0 # Extra strong spatial lock for bkg
    
    int0 = meas[0].copy()
    int1_0 = int0 * frac1
    int2_0 = int0 * frac2
    bkg_0  = int0 * frac_bg
    
    vel1_pix_0 = (cent1 - mid_wave) / disp_scale
    wid1_pix_0 = wid1 / disp_scale
    
    vel2_pix_0 = (cent2 - mid_wave) / disp_scale
    wid2_pix_0 = wid2 / disp_scale
    
    v1_0 = vel1_pix_0 * np.ones_like(int0)
    w1_0 = wid1_pix_0 * np.ones_like(int0)
    
    v2_0 = vel2_pix_0 * np.ones_like(int0)
    w2_0 = wid2_pix_0 * np.ones_like(int0)

    tasks = []
    for i in range(bb):
        x0 = np.stack((int1_0[:,i], v1_0[:,i], w1_0[:,i],
                       int2_0[:,i], v2_0[:,i], w2_0[:,i],
                       bkg_0[:,i]), axis=0).flatten()
        tasks.append((
            x0, meas[:,:,[i]], mask[:,[i]], lam_i, lam_v, lam_w,
            imager.pixelated, imager.spectral_orders, OPTIMIZER, maxiter, DATA_FIDELITY,
            bg_proj_matrix, ratio_i2, ratio_bkg, len(bg_shape_norm)
        ))

    results = Parallel(n_jobs=n_jobs, verbose=10)(
        delayed(_worker_map1d)(*t) for t in tasks
    )
    
    n_out = 7 if return_full else 3
    rec = np.zeros((n_out, aa, bb))
    for i, res_x in enumerate(results):
        rec[:, :, i] = res_x.reshape(7, aa)[:n_out, :]

    losses = []
    return rec, losses
