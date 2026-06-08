from skimage.metrics import structural_similarity as skimage_ssim
from ssrecon.common import _vectorize
from ssrecon.forward import forward_op_torch
import numpy as np
import torch
import torch.nn as nn

@_vectorize(signature='(a,b),(a,b)->()', included=['truth', 'estimate'])
def compare_ssim(*, truth, estimate):
    """Compute the structural similarity index (SSIM) between an estimate
    and ground truth, vectorized over any leading (batch/channel)
    dimensions via ``_vectorize``.

    Decorated with ``@_vectorize(signature='(a,b),(a,b)->()',
    included=['truth', 'estimate'])``, so although the function body
    operates on a single 2D ``(a, b)`` image pair, the decorated callable
    accepts ``truth``/``estimate`` arrays of shape ``(..., a, b)`` and
    returns an SSIM value per leading-dimension slice (e.g. per batch
    element and channel), broadcast via ``numpy.vectorize``. Wraps
    ``skimage.metrics.structural_similarity`` with ``data_range`` set to
    the dynamic range of ``truth`` (``max(truth) - min(truth)``), and
    passes ``estimate`` as the first ("image") argument and ``truth`` as
    the second ("reference") argument to ``skimage_ssim``.

    Args:
        truth (numpy.ndarray): Ground-truth image(s); a single 2D ``(a,
            b)`` array per call after vectorized broadcasting, or an
            ``(..., a, b)`` array/stack when calling the decorated
            function. Keyword-only.
        estimate (numpy.ndarray): Estimated/reconstructed image(s) to
            compare against ``truth``, with matching shape. Keyword-only.

    Returns:
        float or numpy.ndarray: The scalar SSIM value for a single 2D
        image pair, or an array of per-slice SSIM values (one per leading
        "batch" position) when called with higher-dimensional
        ``truth``/``estimate`` via the vectorized wrapper.
    """
    return skimage_ssim(estimate, truth, data_range=np.max(truth) - np.min(truth))

@_vectorize(signature='(a,b),(a,b)->()', included=['truth', 'estimate'])
def nrmse(*, truth, estimate, normalization=None):
    """Compute the (optionally normalized) root-mean-squared error between
    an estimate and ground truth, vectorized over any leading
    (batch/channel) dimensions via ``_vectorize``.

    Decorated with ``@_vectorize(signature='(a,b),(a,b)->()',
    included=['truth', 'estimate'])``, so although the function body
    operates on a single 2D ``(a, b)`` image pair, the decorated callable
    accepts ``truth``/``estimate`` arrays of shape ``(..., a, b)`` and
    returns an NRMSE value per leading-dimension slice, broadcast via
    ``numpy.vectorize`` (note ``normalization`` is excluded from
    broadcasting -- it is a scalar config flag, not present in
    ``included``). Computes ``sqrt(mean((truth - estimate)**2))`` and
    divides it by a normalization factor selected by ``normalization``:
    the standard deviation of ``truth`` (``'sigma'``), its dynamic range
    (``'minmax'``), or 1 (no normalization, the default).

    Args:
        truth (numpy.ndarray): Ground-truth image(s); a single 2D ``(a,
            b)`` array per call after vectorized broadcasting, or an
            ``(..., a, b)`` array/stack when calling the decorated
            function. Keyword-only.
        estimate (numpy.ndarray): Estimated/reconstructed image(s) to
            compare against ``truth``, with matching shape. Keyword-only.
        normalization (str, optional): Normalization scheme for the RMSE
            -- ``'sigma'`` divides by ``std(truth)``, ``'minmax'`` divides
            by ``truth.max() - truth.min()``, and ``None`` applies no
            normalization (divides by 1). Defaults to ``None``. This
            argument is excluded from vectorized broadcasting (treated as
            a scalar config flag shared across all slices).

    Returns:
        float or numpy.ndarray: The scalar (normalized) RMSE value for a
        single 2D image pair, or an array of per-slice values (one per
        leading "batch" position) when called with higher-dimensional
        ``truth``/``estimate`` via the vectorized wrapper.
    """
    if normalization=='sigma':
        norm = np.std(truth)
    elif normalization=='minmax':
        norm = truth.max() - truth.min()
    elif normalization is None:
        norm = 1
    return np.sqrt(np.mean((truth-estimate)**2)) / (norm)


# dy(img): forward finite difference along the second-to-last (row/y) axis,
# i.e. img[..., 1:, :] - img[..., :-1, :]. Returns an array one element
# shorter than `img` along that axis; used as a vertical-gradient building
# block (e.g. for total-variation-style regularizers).
dy = lambda img: img[..., 1:, :] - img[..., :-1, :]
# dx(img): forward finite difference along the last (column/x) axis, i.e.
# img[..., :, 1:] - img[..., :, :-1]. Returns an array one element shorter
# than `img` along that axis; the horizontal counterpart of `dy`.
dx = lambda img: img[..., :, 1:] - img[..., :, :-1]

def nmse_torch(truth, estimate):
    """Compute the mean-squared error between ``truth`` and ``estimate``,
    normalized per-sample-and-channel by the dynamic range (max - min) of
    ``truth`` over its spatial dimensions, then averaged over all
    remaining dimensions into a single scalar. ``torch`` implementation
    (differentiable, suitable as a training loss).

    The normalization range ``maxmin = amax(truth, dim=(2,3)) -
    amin(truth, dim=(2,3))`` is computed independently for each
    ``(batch, channel)`` slice (i.e. per-image, per-channel), so samples
    and channels with different dynamic ranges are weighted comparably
    before the final scalar mean is taken over the batch, channel, and
    spatial dimensions.

    Args:
        truth (torch.Tensor): 4D tensor of shape ``(N, C, H, W)`` holding
            the ground-truth data; also supplies the per-sample,
            per-channel normalization range.
        estimate (torch.Tensor): 4D tensor of shape ``(N, C, H, W)``
            holding the network output / estimate to compare against
            ``truth``.

    Returns:
        torch.Tensor: Scalar tensor holding the dynamic-range-normalized
        mean-squared error, averaged over all batch, channel, and spatial
        positions.
    """
    maxmin = torch.amax(truth, dim=(2,3)) - torch.amin(truth, dim=(2,3))
    return torch.mean(((truth-estimate)/maxmin[:,:,None,None])**2)

def cycle_loss(meas, out, mode='L2'):
    """Compute a measurement-domain ("cycle-consistency") loss: pass the
    network's predicted parameter maps back through the (differentiable)
    slitless forward operator and compare the resulting simulated
    measurements to the actual input measurements.

    Unpacks ``out`` into its ``(intensity, velocity, width)`` channels --
    handling either a batched 4D layout ``(N, 3, H, W)`` (transposed to
    ``(3, N, H, W)`` then unpacked) or an unbatched 3D layout ``(3, H,
    W)`` -- runs them through ``forward_op_torch`` (using its default
    spectral orders/pixelation) to obtain simulated measurements, and
    returns either the mean squared error (``mode='L2'``) or mean absolute
    error (``mode='L1'``) between those simulated measurements and
    ``meas``.

    Args:
        meas (torch.Tensor): The actual (ground-truth / network-input)
            measurement tensor, with shape matching the output of
            ``forward_op_torch`` for ``out``'s batching (4D ``(N, K, H,
            W)`` or 3D ``(K, H, W)``, ``K`` = number of spectral orders).
        out (torch.Tensor): The network's predicted parameter-map tensor,
            either batched ``(N, 3, H, W)`` or unbatched ``(3, H, W)``,
            with channels ``(intensity, velocity, width)``.
        mode (str): Discrepancy metric to compute between the simulated
            and actual measurements -- ``'L2'`` for mean squared error or
            ``'L1'`` for mean absolute error. Defaults to ``'L2'``.

    Returns:
        torch.Tensor: Scalar tensor holding the measurement-domain loss
        (mean squared or mean absolute error, per ``mode``) between the
        forward-simulated measurements of ``out`` and ``meas``.
    """
    if len(out.shape) == 4:
        inten, vel, width = out.transpose(1,0)
    elif len(out.shape) == 3:
        inten, vel, width = out
    if mode=='L2':
        return torch.mean((forward_op_torch(inten, vel, width) - meas)**2)
    elif mode=='L1':
        return torch.mean(torch.abs((forward_op_torch(inten, vel, width) - meas)))

def combine_losses(
    losses_param=[nn.L1Loss()],
    losses_meas=[cycle_loss],
    lam=[1,1],
):
    """Build a single combined loss function out of a set of
    parameter-domain and measurement-domain loss functions, each scaled by
    its own weight.

    Validates that ``lam`` provides exactly one weight per loss function
    (across both lists, in order: all of ``losses_param`` first, then all
    of ``losses_meas``), then returns a closure ``combined`` that, given
    the network's inputs/outputs/labels as keyword arguments, evaluates
    every parameter-domain loss as ``loss_func(truth, out)`` and every
    measurement-domain loss as ``loss_func(meas, out)``, each multiplied
    by its corresponding entry of ``lam``, and sums the results into a
    single scalar.

    Args:
        losses_param (list[Callable]): List of loss functions that each
            take ``(truth, out)`` -- the ground-truth parameter maps and
            the network's predicted parameter maps -- and return a scalar
            loss (e.g. ``nn.L1Loss()``, ``nmse_torch``). Defaults to
            ``[nn.L1Loss()]``.
        losses_meas (list[Callable]): List of loss functions that each
            take ``(meas, out)`` -- the network's input measurements and
            its predicted parameter maps -- and return a scalar
            measurement-domain loss (e.g. ``cycle_loss``). Defaults to
            ``[cycle_loss]``.
        lam (list[float]): List of scalar weights, one per loss function,
            in the order ``losses_param`` followed by ``losses_meas``.
            Its length must equal ``len(losses_param) + len(losses_meas)``.
            Defaults to ``[1, 1]``.

    Returns:
        Callable[..., torch.Tensor]: ``combined``, a function that accepts
        keyword arguments ``truth`` (ground-truth parameter maps), ``out``
        (network predictions), and ``meas`` (network input measurements),
        and returns the scalar weighted sum of all configured
        parameter-domain and measurement-domain losses.

    Raises:
        AssertionError: If ``len(lam) != len(losses_param) +
            len(losses_meas)``.
    """
    assert len(lam) == len(losses_param) + len(losses_meas), "wrong length for lam"
    def combined(**kwargs):
        """Evaluate and sum every configured weighted loss term for one
        batch of network inputs/outputs/labels.

        Args:
            **kwargs: Keyword arguments providing the data needed by the
                configured loss functions -- specifically ``truth`` (the
                ground-truth parameter-map tensor, passed to each
                ``losses_param`` function alongside ``out``), ``out`` (the
                network's predicted parameter-map tensor, passed to every
                loss function), and ``meas`` (the network's input
                measurement tensor, passed to each ``losses_meas``
                function alongside ``out``).

        Returns:
            torch.Tensor or int: The scalar sum of
            ``lam[i] * losses_param[i](truth, out)`` over all parameter
            losses plus ``lam[j] * losses_meas[j](meas, out)`` over all
            measurement losses (an ``int`` 0 in the degenerate case where
            both loss lists are empty).
        """
        truth = kwargs['truth']
        out = kwargs['out']

        loss = 0
        ctr = 0
        if len(losses_param)>0:
            for loss_func in losses_param:
                loss += lam[ctr]*loss_func(truth, kwargs['out'])
                ctr += 1

        if len(losses_meas)>0:
            for loss_func in losses_meas:
                loss += lam[ctr]*loss_func(kwargs['meas'], out)
                ctr += 1

        return loss

    return combined