import glob, os
from collections import defaultdict

import numpy as np
import torch
from ssrecon.forward import add_noise, forward_op_torch
from torch.utils.data import Dataset

WAVELENGTH = 195.117937907451
SPEEDOFLIGHT = 299792.458

def _log(x, eps=1.0):
    """Backend-agnostic ``log(x + eps)``, dispatching to ``torch`` or
    ``numpy`` depending on the input type.

    Args:
        x (torch.Tensor | numpy.ndarray | float): Value(s) to take the
            shifted log of.
        eps (float): Additive offset applied before taking the log (keeps
            the argument positive / avoids ``log(0)`` for small/zero ``x``).

    Returns:
        torch.Tensor | numpy.ndarray | float: ``log(x + eps)``, of the same
        backend (torch vs. numpy) and broadcasting shape as ``x``.
    """
    return torch.log(x + eps) if torch.is_tensor(x) else np.log(x + eps)

def _exp(x):
    """Backend-agnostic ``exp(x)``, dispatching to ``torch`` or ``numpy``
    depending on the input type. Inverse of ``_log`` up to the additive
    ``eps`` shift (callers subtract ``eps`` themselves after exponentiating).

    Args:
        x (torch.Tensor | numpy.ndarray | float): Value(s) to exponentiate.

    Returns:
        torch.Tensor | numpy.ndarray | float: ``exp(x)``, of the same
        backend and broadcasting shape as ``x``.
    """
    return torch.exp(x) if torch.is_tensor(x) else np.exp(x)

# mode='log_zscore': z-score of log(x + 1.0); requires norm_stats.npy keys
#   int_log_mean/std, meas_log_mean/std (see scripts/update_v5_log_stats.py).
# mode='linear': divide intensity by 6000 (legacy). Vel/width always z-scored.

def meas_transform(meas, stats=None, mode='log_zscore'):
    """Normalize a raw (photon-count-domain) measurement stack into the
    space the network is trained on.

    Two modes are supported:

      - ``'linear'``: divide by a fixed constant (6000) -- a legacy scheme
        kept for backward compatibility with older checkpoints.
      - ``'log_zscore'`` (default, used by the published models): z-score of
        ``log(meas + 1)`` using the training-set statistics
        ``stats['meas_log_mean']``/``stats['meas_log_std']``. Inputs are
        first floored at ``-1 + 1e-6`` -- just enough to keep
        ``log(meas + 1)`` finite for Gaussian-noised measurements that can
        dip slightly below ``-1`` -- and *not* clamped up to
        ``stats['meas_min']``, since the published models were trained on
        unclamped inputs and clamping there would corrupt legitimate faint
        pixels and create a train/inference mismatch.

    Args:
        meas (torch.Tensor | numpy.ndarray): Raw measurement stack (any
            shape; the transform is elementwise).
        stats (dict | None): Normalization statistics dict (as produced by
            ``build_dataset.generate_dataset.compute_norm_stats`` /
            ``ssrecon`` ``norm_stats.npy``). Required when
            ``mode='log_zscore'`` (must contain ``meas_log_mean`` and
            ``meas_log_std``); ignored for ``mode='linear'``.
        mode (str): Normalization scheme, ``'linear'`` or ``'log_zscore'``.

    Returns:
        torch.Tensor | numpy.ndarray: The normalized measurement stack, same
        type and shape as ``meas``.

    Raises:
        ValueError: If ``mode='log_zscore'`` and ``stats`` is ``None``, or
            if ``mode`` is not one of the supported values.
    """
    if mode == 'linear':
        return meas/6000
    elif mode == 'log_zscore':
        if stats is None:
            raise ValueError("stats required for log_zscore mode")
        # Guard only against log(meas + 1) going NaN, i.e. meas <= -1 (can happen
        # for Gaussian-noised measurements). Clean and Poisson measurements are
        # always positive, so this is a no-op for them. NOTE: do not clamp up to
        # meas_min -- that would alter legitimate faint pixels and mismatch the
        # published models, which were trained on unclamped inputs.
        floor = -1.0 + 1e-6
        meas = meas.clamp(min=floor) if torch.is_tensor(meas) else np.maximum(meas, floor)
        return (_log(meas) - stats['meas_log_mean']) / stats['meas_log_std']
    raise ValueError(f"Unknown mode: {mode!r}")

def meas_inv_transform(meas, stats=None, mode='log_zscore'):
    """Invert ``meas_transform``: map a normalized measurement stack back
    into raw photon-count-domain units.

    Args:
        meas (torch.Tensor | numpy.ndarray): Normalized measurement stack
            (any shape; the transform is elementwise), as produced by
            ``meas_transform``.
        stats (dict | None): Normalization statistics dict. Required when
            ``mode='log_zscore'`` (must contain ``meas_log_mean`` and
            ``meas_log_std``); ignored for ``mode='linear'``.
        mode (str): Normalization scheme used to produce ``meas`` --
            ``'linear'`` or ``'log_zscore'``. Must match the mode used in
            the corresponding ``meas_transform`` call.

    Returns:
        torch.Tensor | numpy.ndarray: The de-normalized measurement stack in
        raw physical (photon-count-domain) units, same type and shape as
        ``meas``.

    Raises:
        ValueError: If ``mode='log_zscore'`` and ``stats`` is ``None``, or
            if ``mode`` is not one of the supported values.
    """
    if mode == 'linear':
        return meas*6000
    elif mode == 'log_zscore':
        if stats is None:
            raise ValueError("stats required for log_zscore mode")
        return _exp(meas * stats['meas_log_std'] + stats['meas_log_mean']) - 1.0
    raise ValueError(f"Unknown mode: {mode!r}")

def param_transform(params, stats=None, mode='log_zscore'):
    """Normalize a ground-truth ``[int, vel, width]`` parameter stack
    in-place into the space the network is trained to predict.

    Intensity is normalized according to ``mode`` (``'linear'``: divide by
    6000, legacy; ``'log_zscore'``: z-score of ``log(int + 1)`` using
    ``stats['int_log_mean']``/``stats['int_log_std']``). Velocity and width
    are *always* z-scored using ``stats['vel_mean']``/``stats['vel_std']``
    and ``stats['width_mean']``/``stats['width_std']`` respectively,
    regardless of ``mode``.

    Args:
        params (torch.Tensor | numpy.ndarray): Parameter stack of shape
            ``(..., 3, H, W)`` with channel order ``[int, vel, width]``.
            Modified in place (and also returned).
        stats (dict): Normalization statistics dict (as produced by
            ``build_dataset.generate_dataset.compute_norm_stats``). Must
            contain ``vel_mean``/``vel_std``/``width_mean``/``width_std``
            always, plus ``int_log_mean``/``int_log_std`` when
            ``mode='log_zscore'``. Required (unlike ``meas_transform``,
            this function needs ``stats`` even in ``'linear'`` mode, for the
            velocity/width z-scoring).
        mode (str): Intensity normalization scheme, ``'linear'`` or
            ``'log_zscore'``.

    Returns:
        torch.Tensor | numpy.ndarray: ``params``, normalized in place and
        returned for convenience.

    Raises:
        ValueError: If ``stats`` is ``None``, or if ``mode`` is not one of
            the supported values.
    """
    if stats is None:
        raise ValueError("stats required for param_transform")
    if mode == 'linear':
        params[0] = params[0] / 6000
    elif mode == 'log_zscore':
        params[0] = (_log(params[0]) - stats['int_log_mean']) / stats['int_log_std']
    else:
        raise ValueError(f"Unknown mode: {mode!r}")
    params[1] = (params[1] - stats['vel_mean']) / stats['vel_std']
    params[2] = (params[2] - stats['width_mean']) / stats['width_std']
    return params

def param_inv_transform(params, w_kms=False, stats=None, mode='log_zscore'):
    """Invert ``param_transform``: map a normalized ``[..., int, vel,
    width, ...]`` parameter stack back into physical units (in place).

    Operates on the channel-3 axis (``params[..., c, :, :]``) so it works on
    both single samples ``(3, H, W)`` and batches ``(N, 3, H, W)``. Width is
    de-normalized in its native storage unit (Angstroms); pass
    ``w_kms=True`` to additionally convert it to km/s.

    Args:
        params (torch.Tensor | numpy.ndarray): Normalized parameter stack of
            shape ``(..., 3, H, W)`` with channel order ``[int, vel,
            width]``, as produced by ``param_transform``. Modified in place
            (and also returned).
        w_kms (bool): If ``True``, convert the de-normalized line width from
            Angstroms to km/s via ``width_kms = width_angstrom *
            (SPEEDOFLIGHT / WAVELENGTH)`` after de-normalizing it.
        stats (dict): Normalization statistics dict, with the same key
            requirements as ``param_transform`` for the given ``mode``.
        mode (str): Intensity de-normalization scheme used to produce
            ``params`` -- ``'linear'`` or ``'log_zscore'``. Must match the
            mode used in the corresponding ``param_transform`` call.

    Returns:
        torch.Tensor | numpy.ndarray: ``params``, de-normalized in place
        (intensity and velocity always in physical units; width in
        Angstroms, or km/s if ``w_kms=True``) and returned for convenience.

    Raises:
        ValueError: If ``stats`` is ``None``, or if ``mode`` is not one of
            the supported values.
    """
    if stats is None:
        raise ValueError("stats required for param_inv_transform")
    if mode == 'linear':
        params[...,0,:,:] = params[...,0,:,:] * 6000
    elif mode == 'log_zscore':
        params[...,0,:,:] = _exp(
            params[...,0,:,:] * stats['int_log_std'] + stats['int_log_mean']
        ) - 1.0
    else:
        raise ValueError(f"Unknown mode: {mode!r}")
    params[...,1,:,:] = stats['vel_std'] * params[...,1,:,:] + stats['vel_mean']
    params[...,2,:,:] = stats['width_std'] * params[...,2,:,:] + stats['width_mean']
    if w_kms: # conversion from A to km/s
        params[...,2,:,:] *= SPEEDOFLIGHT/WAVELENGTH
    return params

class BasicDataset(Dataset):
    """Loads a pre-built EIS patch split (train/val/test) into memory and
    serves ``(measurement, parameter_map)`` pairs for training/evaluation.

    On construction, every ``data*.npy`` patch dict in
    ``<data_dir>/<fold>/`` is loaded and stacked into two in-memory float32
    arrays: ``self.meas`` (shape ``(N, K, H, W)``, the first ``numdetectors``
    of the 5 simulated orders ``meas_0``, ``meas_-1``, ``meas_1``,
    ``meas_-2``, ``meas_2``) and ``self.params`` (shape ``(N, 3, H, W)``,
    the ``int``/``vel``/``width`` ground truth). Per-item noise and
    normalization are applied lazily in ``__getitem__`` rather than at
    load time.

    If a sibling ``norm_stats.npy`` exists at ``<data_dir>/../norm_stats.npy``
    it is loaded into ``self.stats`` (otherwise ``self.stats`` is ``None``);
    this is the dict consumed by ``transform``/``target_transform``
    (typically ``meas_transform``/``param_transform`` from this module).
    """

    def __init__(self, data_dir, fold='train', transform=None,
        target_transform=None, dbsnr=None, noise_model=None, numdetectors=3):
        """Load and stack one split of a pre-built EIS patch dataset.

        Args:
            data_dir (str): Path to the dataset's ``data`` directory,
                containing ``train``/``val``/``test`` subfolders and a
                sibling ``norm_stats.npy`` (i.e. ``<DSET_ROOT>/data``).
            fold (str): Which split to load -- one of ``'train'``, ``'val'``,
                or ``'test'``. Selects ``<data_dir>/<fold>/`` as the source
                directory and sets the corresponding ``self.train``/
                ``self.val``/``self.test`` flag.
            transform (Callable | None): Optional callable applied to each
                noised measurement stack in ``__getitem__`` (e.g.
                ``functools.partial(meas_transform, stats=...)``).
            target_transform (Callable | None): Optional callable applied to
                each parameter-map stack in ``__getitem__`` (e.g.
                ``functools.partial(param_transform, stats=...)``).
            dbsnr (float | None): Target signal-to-noise ratio in dB passed
                through to ``add_noise`` for each sampled measurement; if
                ``None``, no noise is added (``no_noise=True``).
            noise_model (str | None): Noise model passed through to
                ``add_noise`` (e.g. ``'poisson'``, ``'Gaussian'``); ignored
                when ``dbsnr`` is ``None``.
            numdetectors (int): Number of spectral-order measurement
                channels ``K`` to keep, taken as the first ``numdetectors``
                of the 5 simulated orders (``meas_0``, ``meas_-1``,
                ``meas_1``, ``meas_-2``, ``meas_2``) in that order.

        Returns:
            None.
        """
        self.data_dir = data_dir
        self.train = False
        self.val = False
        self.transform = transform
        self.target_transform = target_transform
        self.dbsnr = dbsnr
        self.noise_model = noise_model
        self.numdetectors = numdetectors
        stats_path = os.path.normpath(os.path.join(data_dir, '..', 'norm_stats.npy'))
        self.stats = np.load(stats_path, allow_pickle=True).item() if os.path.exists(stats_path) else None

        if fold == 'train':
            self.train = True
            self.task_dir = os.path.join(data_dir, 'train')
        elif fold == 'val':
            self.val = True
            self.task_dir = os.path.join(data_dir, 'val')
        elif fold == 'test':
            self.test = True
            self.task_dir = os.path.join(data_dir, 'test')

        self.files = glob.glob(self.task_dir+'/data*.npy')
        self.files.sort()

        meas_list, params_list = [], []
        for file in self.files:
            data = np.load(file, allow_pickle=True).item()
            params_list.append(np.stack([data['int'], data['vel'], data['width']]))
            meas_list.append(np.stack([data['meas_0'], data['meas_-1'],
                data['meas_1'], data['meas_-2'], data['meas_2']])[:numdetectors])
        self.meas = np.stack(meas_list).astype(np.float32)      # (N, K, H, W)
        self.params = np.stack(params_list).astype(np.float32)  # (N, 3, H, W)

        self.transform = transform
        self.target_transform = target_transform

    def __len__(self):
        """Number of patches in this split.

        Args:
            None.

        Returns:
            int: The number of loaded patch files (``len(self.files)``,
            equivalently ``self.meas.shape[0]``).
        """
        return len(self.files)

    def __getitem__(self, idx):
        """Fetch one ``(measurement, parameter_map)`` pair, with noise and
        normalization applied.

        Returns independent copies of the cached arrays (so in-place
        transforms below don't mutate ``self.meas``/``self.params`` --
        critical when the ``DataLoader`` uses ``persistent_workers=True``),
        adds noise to the measurement in the raw photon-count domain (before
        any transform -- Poisson noise is ill-defined on
        negative/normalized values, and under linear scaling this ordering
        is mathematically equivalent to transform-then-noise), then applies
        ``self.transform``/``self.target_transform`` if set.

        Args:
            idx (int): Index of the patch to fetch, in
                ``[0, len(self))``.

        Returns:
            tuple[numpy.ndarray, numpy.ndarray]:
                ``meas`` -- the (optionally noised and transformed)
                measurement stack, shape ``(numdetectors, H, W)``,
                ``float32``.
                ``params`` -- the (optionally transformed) ground-truth
                parameter stack ``[int, vel, width]``, shape ``(3, H, W)``,
                ``float32``.
        """
        # Copy so the in-place transforms below don't mutate the shared base
        # arrays — critical when DataLoader uses persistent_workers=True.
        meas = self.meas[idx].copy()
        params = self.params[idx].copy()

        # Noise must be applied in the raw photon-count domain (Poisson is
        # ill-defined on negative/normalized values), so we noise first then
        # transform. Under linear scaling this is mathematically equivalent
        # to the previous transform-then-noise ordering.
        meas = add_noise(meas, dbsnr=self.dbsnr, no_noise=self.dbsnr==None,
            noise_model=self.noise_model)

        if self.transform is not None:
            meas = self.transform(meas)

        if self.target_transform is not None:
            params = self.target_transform(params)

        return meas, params
