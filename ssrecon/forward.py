import numpy as np
import torch
from scipy.special import erf
import matplotlib
import matplotlib.pyplot as plt
from scipy.ndimage import convolve1d

SPEED_OF_LIGHT = 299792.458

def gauss(x, mean, sigma):
    """Evaluate the (impulse-sampled) normalized Gaussian probability
    density function elementwise, in ``numpy``.

    Computes ``1 / (sigma * sqrt(2*pi)) * exp(-0.5 * ((x - mean) / sigma)**2)``,
    i.e. the value of the Gaussian density at ``x`` -- as opposed to
    ``gauss_pix``, which integrates the density over a unit pixel instead
    of sampling it at a point. Used as the (non-pixelated) spectral line
    profile in ``forward_op``/``datacube_generator`` when ``pixelated`` is
    False.

    Args:
        x (numpy.ndarray): Points (e.g. pixel/wavelength offsets) at which
            to evaluate the density. Broadcastable against ``mean`` and
            ``sigma``.
        mean (numpy.ndarray or float): Mean (center) of the Gaussian,
            broadcastable against ``x``.
        sigma (numpy.ndarray or float): Standard deviation (width) of the
            Gaussian, broadcastable against ``x``.

    Returns:
        numpy.ndarray: Elementwise Gaussian density values, with the
        broadcast shape of ``x``, ``mean``, and ``sigma``.
    """
    return 1 / sigma / (2*np.pi)**0.5 * np.exp(-0.5*((x-mean)/sigma)**2)

def gauss_pix(x, mean, sigma):
    """Evaluate the pixel-integrated Gaussian profile elementwise, in
    ``numpy``, using the analytic error-function integral over each unit
    pixel.

    Computes ``0.5 * (erf((x - mean + 0.5) / (sqrt(2)*sigma)) -
    erf((x - mean - 0.5) / (sqrt(2)*sigma)))``, i.e. the integral of the
    Gaussian density (as evaluated by ``gauss``) over the unit-width pixel
    centered at each point of ``x``. This models a detector that integrates
    incident flux over each pixel's finite extent rather than sampling the
    continuous spectrum at the pixel's midpoint, and is used as the
    spectral line profile in ``forward_op``/``datacube_generator`` when
    ``pixelated`` is True.

    Args:
        x (numpy.ndarray): Points (e.g. pixel/wavelength offsets) at the
            center of each unit pixel over which the Gaussian is
            integrated. Broadcastable against ``mean`` and ``sigma``.
        mean (numpy.ndarray or float): Mean (center) of the Gaussian,
            broadcastable against ``x``.
        sigma (numpy.ndarray or float): Standard deviation (width) of the
            Gaussian, broadcastable against ``x``.

    Returns:
        numpy.ndarray: Elementwise pixel-integrated Gaussian values, with
        the broadcast shape of ``x``, ``mean``, and ``sigma``.
    """
    return 0.5 * (
        erf((x-mean+0.5)/(2**0.5*sigma)) -
        erf((x-mean-0.5)/(2**0.5*sigma))
    )

def gauss_torch(x, mean, sigma):
    """``torch``-differentiable counterpart of ``gauss``: evaluate the
    (impulse-sampled) normalized Gaussian probability density function
    elementwise.

    Computes ``1 / (sigma * sqrt(2*pi)) * exp(-0.5 * ((x - mean) / sigma)**2)``
    using ``torch.exp`` so the result remains part of an autograd graph
    when ``x``, ``mean``, and/or ``sigma`` are ``torch.Tensor``s requiring
    gradient. Used as the (non-pixelated) spectral line profile in
    ``forward_op_torch`` when ``pixelated`` is False (e.g. inside the DPS
    guidance forward operator).

    Args:
        x (torch.Tensor): Points (e.g. pixel/wavelength offsets) at which
            to evaluate the density. Broadcastable against ``mean`` and
            ``sigma``.
        mean (torch.Tensor or float): Mean (center) of the Gaussian,
            broadcastable against ``x``.
        sigma (torch.Tensor or float): Standard deviation (width) of the
            Gaussian, broadcastable against ``x``.

    Returns:
        torch.Tensor: Elementwise Gaussian density values, with the
        broadcast shape of ``x``, ``mean``, and ``sigma``.
    """
    return 1 / sigma / (2*np.pi)**0.5 * torch.exp(-0.5*((x-mean)/sigma)**2)

def gauss_pix_torch(x, mean, sigma):
    """``torch``-differentiable counterpart of ``gauss_pix``: evaluate the
    pixel-integrated Gaussian profile elementwise using ``torch.erf``.

    Computes ``0.5 * (erf((x - mean + 0.5) / (sqrt(2)*sigma)) -
    erf((x - mean - 0.5) / (sqrt(2)*sigma)))`` with ``torch.erf`` so the
    result remains part of an autograd graph when the inputs are
    ``torch.Tensor``s requiring gradient. Used as the spectral line
    profile in ``forward_op_torch`` when ``pixelated`` is True (e.g.
    inside the DPS guidance forward operator, where it must remain
    differentiable with respect to the estimated source parameters).

    Args:
        x (torch.Tensor): Points (e.g. pixel/wavelength offsets) at the
            center of each unit pixel over which the Gaussian is
            integrated. Broadcastable against ``mean`` and ``sigma``.
        mean (torch.Tensor or float): Mean (center) of the Gaussian,
            broadcastable against ``x``.
        sigma (torch.Tensor or float): Standard deviation (width) of the
            Gaussian, broadcastable against ``x``.

    Returns:
        torch.Tensor: Elementwise pixel-integrated Gaussian values, with
        the broadcast shape of ``x``, ``mean``, and ``sigma``.
    """
    return 0.5 * (
        torch.erf((x-mean+0.5)/(2**0.5*sigma)) -
        torch.erf((x-mean-0.5)/(2**0.5*sigma))
    )

def forward_op(
    true_intensity=None,
    true_doppler=None,
    true_linewidth=None,
    param3d=None,
    pixelated=False,
    mask=None,
    spectral_orders=[0,-1,1]):
    """Simulate noise-free slitless-imager measurements at the requested
    spectral orders from 2D maps of intensity, Doppler shift, and line
    width, in ``numpy`` (the non-differentiable, single-sample
    counterpart of ``forward_op_torch``).

    For each requested spectral order ``a``: the order-0 measurement is
    simply the (optionally masked) intensity map; for nonzero orders, each
    detector column is treated independently and is computed as a
    correlation of a per-column Gaussian line-spread kernel (centered at
    ``a * doppler`` with width ``|a| * linewidth``, evaluated via
    ``gauss``/``gauss_pix`` over all pairwise pixel-index differences
    ``diffrange``) against the (masked) intensity along that column --
    implemented with ``np.einsum``. This models how each diffraction order
    spreads a column's spectral-line emission across detector rows
    according to the local Doppler shift and line width.

    Args:
        true_intensity (numpy.ndarray, optional): 2D array of shape
            ``(H, W)`` of true intensity values. Ignored if ``param3d`` is
            given. Required (directly or via ``param3d``) for the
            computation.
        true_doppler (numpy.ndarray, optional): 2D array of shape
            ``(H, W)`` of true Doppler shifts, in units of pixels.
            Ignored if ``param3d`` is given.
        true_linewidth (numpy.ndarray, optional): 2D array of shape
            ``(H, W)`` of true spectral line widths, in units of pixels.
            Ignored if ``param3d`` is given.
        param3d (numpy.ndarray, optional): Stacked array of shape
            ``(3, H, W)`` containing ``(true_intensity, true_doppler,
            true_linewidth)``; if provided, it takes precedence over the
            individually-supplied arrays and is unpacked into them.
        pixelated (bool): If True, use ``gauss_pix`` (the analytic
            pixel-integrated Gaussian) as the line-spread profile instead
            of ``gauss`` (impulse-sampled at the pixel midpoint). Defaults
            to False.
        mask (numpy.ndarray, optional): Binary array of shape ``(H, W)``
            applied multiplicatively to the intensity map before computing
            every order's measurement (1 = keep, 0 = exclude). If
            ``None``, an all-ones mask (no masking) is used. Must match
            ``true_intensity``'s shape if provided.
        spectral_orders (list[int]): List of integer diffraction orders to
            simulate measurements for; determines both which orders are
            computed and the ordering of the first axis of the returned
            array. Defaults to ``[0, -1, 1]``.

    Returns:
        numpy.ndarray: ``measurements``, a 3D array of shape
        ``(len(spectral_orders), H, W)`` holding the noise-free simulated
        detector measurement for each requested spectral order, in the
        same order as ``spectral_orders``.
    """
    gauss_func = gauss_pix if pixelated else gauss
    if param3d is not None:
        true_intensity, true_doppler, true_linewidth = param3d
    if mask is not None:
        assert true_intensity.shape == mask.shape, "Mask shape does not match detector shape"
    else:
        mask = np.ones_like(true_intensity)
    aa, bb = true_intensity.shape
    out = np.zeros((len(spectral_orders),)+(aa,bb))
    diffrange = np.arange(aa)[np.newaxis,:,np.newaxis]-np.arange(aa)[np.newaxis,np.newaxis,:]
    # assume columns of detector are independent
    for z,a in enumerate(spectral_orders):
        if a == 0:
            out[z] = mask * true_intensity.copy()
            continue
        out[z] = np.einsum(
            'kij,kj->ki',
            gauss_func(
                diffrange, 
                a*true_doppler.transpose(1,0)[:,np.newaxis,:], 
                abs(a)*true_linewidth.transpose(1,0)[:,np.newaxis,:]
            ), 
            mask.transpose(1,0) * true_intensity.transpose(1,0)
        ).transpose(1,0)
    return out

def datacube_generator(param3d, pixelated=True, lamdim=64):
    """Synthesize a 3D spectral data cube ``(lambda, y, x)`` from 2D
    ``(intensity, velocity, width)`` parameter maps by evaluating a single
    Gaussian spectral line profile at every spatial pixel along a
    ``lamdim``-pixel wavelength axis centered at index ``lamdim // 2``.

    For each spatial pixel, the emitted spectrum is modeled as a Gaussian
    centered at ``velocity + lamdim//2`` (i.e. the Doppler shift offsets
    the line from the cube's central wavelength index) with standard
    deviation ``width`` (both in pixel units), evaluated via ``gauss`` or
    ``gauss_pix`` (selected by ``pixelated``) and scaled by the pixel's
    ``intensity``. This is the simplified per-pixel spectral model used by
    the tomographic forward path (``forward_op_tomo_3d``, via
    ``Imager.get_measurements(tomo=True)``), as opposed to the
    direct-correlation model in ``forward_op``/``forward_op_torch``.

    Args:
        param3d (numpy.ndarray): Stacked parameter array of shape
            ``(3, H, W)`` containing ``(intensity, velocity, width)`` maps,
            with velocity and width given in pixel units.
        pixelated (bool): If True, use ``gauss_pix`` (the analytic
            pixel-integrated Gaussian line profile); if False, use
            ``gauss`` (impulse-sampled at the pixel midpoint). Defaults to
            True.
        lamdim (int): Number of pixels along the synthesized wavelength
            axis (the cube's leading dimension); the Gaussian line center
            is offset by ``lamdim // 2`` so that zero Doppler shift maps to
            the central wavelength index. Defaults to 64.

    Returns:
        numpy.ndarray: ``cube``, a 3D array of shape ``(lamdim, H, W)``
        holding the synthesized spectral data cube, with each spatial
        pixel's spectrum given by an intensity-scaled Gaussian line
        profile centered at its Doppler-shifted wavelength index.
    """
    # M,N = param3d.shape[1:]
    gauss_func = gauss_pix if pixelated else gauss
    cube = gauss_func(
        np.arange(lamdim)[:,np.newaxis,np.newaxis],
        param3d[1][np.newaxis,:,:] + lamdim//2,
        param3d[2][np.newaxis,:,:]
    )
    cube *= param3d[0][np.newaxis,:,:]
    return cube

def tomomtx_gen(shape, orders=[0,-1,1]):
    """Build the explicit dense tomographic projection matrix that maps a
    flattened ``(M, N)`` detector-plane image to its stacked
    column-projection measurements at the requested diffraction orders.

    For each requested order, constructs one row per output projection bin
    by indicator/weight vectors over the flattened ``(M, N)`` grid,
    according to the geometry of that order's projection direction:
    ``order == 0`` projects along columns directly (each row selects all
    pixels in one column); ``order == 'inf'`` projects along rows (each
    row selects all pixels in one row); ``abs(order) == 1`` shears the
    column index by the row offset from the vertical center
    (``cols + order * (rows - M//2)``) and bins by the resulting integer
    map value; ``abs(order) == 2`` uses the same sheared map but with a
    triangular (linear-interpolation) weighting kernel of half-width 2
    instead of a hard indicator, to approximate fractional-pixel overlap.
    The per-order matrices are stacked (concatenated along the row axis)
    into a single dense projection matrix.

    Args:
        shape (tuple[int, int]): ``(M, N)`` shape of the detector-plane
            image the matrix operates on (number of rows, number of
            columns).
        orders (list[int or str]): List of diffraction orders to build
            projection rows for. Supports ``0`` (direct column readout),
            ``'inf'`` (row readout), ``±1`` (sheared hard-binned
            projection), and ``±2`` (sheared triangular-weighted
            projection). Defaults to ``[0, -1, 1]``.

    Returns:
        numpy.ndarray: Dense projection matrix of shape
        ``(n_rows_total, M*N)`` -- the vertical concatenation of the
        per-order projection matrices -- suitable for multiplying a
        flattened ``(M*N,)`` image vector to obtain the stacked
        measurement vector for all requested orders.
    """
    M,N = shape
    cols = np.outer(np.ones(M),np.arange(N))
    rows = np.outer(np.arange(M), np.ones(N))
    mtx = []
    for order in orders:
        mtx_i=[]
        if order==0:
            for i in range(N):
                mtx_i.append((cols==i).flatten())
            mtx.append(np.array(mtx_i).astype(int))
        elif order=='inf':
            for i in range(M):
                mtx_i.append((rows==i).flatten())
            mtx.append(np.array(mtx_i).astype(int))
        elif abs(order)==1:
            map_o = cols + order * (rows-M//2)
            for i in range(N):
                mtx_i.append((map_o==i).flatten())
            mtx.append(np.array(mtx_i).astype(int))
        elif abs(order)==2:
            map_o = cols + order * (rows-M//2)
            for i in range(N):
                temp = abs(map_o-i)
                temp[temp<2] = 1-0.5*temp[temp<2]
                temp *= temp<2
                mtx_i.append(0.5*temp.flatten())
            mtx.append(np.array(mtx_i))
    return np.concatenate(mtx, axis=0)


interp2d = np.vectorize(np.interp, signature='(m),(n),(n)->(m)')
"""Callable[[numpy.ndarray, numpy.ndarray, numpy.ndarray], numpy.ndarray]:
``numpy.interp`` generalized over a leading batch dimension via
``numpy.vectorize`` with signature ``'(m),(n),(n)->(m)'`` -- i.e. given
batched query points, x-coordinates, and y-coordinates (each with a
matching leading batch axis), returns batched 1D-interpolated values.
Currently unused within this module but kept available as a vectorized
``np.interp`` helper."""


def forward_op_tomo_3d(dc, orders=[0,-1,1], inf=False):
    """Simulate tomographic slitless-imager measurements by projecting a
    3D spectral data cube ``(lambda, y, x)`` onto the detector plane along
    each requested diffraction order, modeling each order's characteristic
    spectral smearing and shift.

    Axis 0 of ``dc`` is the wavelength axis (increasing index =
    increasing wavelength) and axis 1 is the spatial dispersion direction.
    For ``order == 0``, the projection is simply the cube summed over the
    wavelength axis (the un-dispersed image). For nonzero orders: a
    spectral blurring kernel is first applied along the dispersion axis to
    model the broadening induced by that order's dispersion -- a boxcar of
    width ``abs(order)`` for ``abs(order) > 1``, additionally symmetrized
    with a ``[0.5, 0.5]`` convolution when ``abs(order)`` is even to
    correct a half-pixel centering shift (orders with ``abs(order) == 1``
    skip blurring, since a width-1 boxcar is the identity); the cube is
    then zero-padded along the dispersion axis by ``abs(order) * (K - 1)``
    pixels (``K`` = number of wavelength planes) and each wavelength plane
    ``i`` is rolled by ``order * (i - K//2)`` pixels along that axis to
    apply the order-dependent spectral shift; finally the shifted/padded
    planes are summed and cropped back to the original spatial extent,
    yielding that order's 2D projected measurement.

    Args:
        dc (numpy.ndarray): Spectral data cube of shape ``(K, M, N)``,
            with axis 0 the wavelength axis (``K`` planes), axis 1 the
            spatial dispersion direction, and axis 2 the orthogonal
            spatial direction.
        orders (list[int]): List of integer diffraction orders to
            simulate projections for; determines both which orders are
            computed and the ordering of the first axis of the returned
            array. Defaults to ``[0, -1, 1]``.
        inf (bool): If True, additionally compute and return the
            "infinite-order" (pure spectral, no spatial dispersion)
            projection -- the cube summed along the spatial dispersion
            axis (axis 1) -- alongside the per-order projections. Defaults
            to False.

    Returns:
        numpy.ndarray or tuple[numpy.ndarray, numpy.ndarray]: If ``inf``
        is False, returns ``projs``, an array of shape
        ``(len(orders), M, N)`` stacking the simulated 2D projection for
        each requested order, in the same order as ``orders``. If ``inf``
        is True, returns ``(projs, dc_i)`` where ``dc_i`` is the
        spectral-only projection of shape ``(K, N)`` obtained by summing
        ``dc`` along the spatial dispersion axis.
    """
    # axis 0 is lambda (index up -> lambda up), axis 1 is dispersion direction
    K,M,N = dc.shape
    projs = []

    for a in orders:
        if a==0:
            projs.append(np.sum(dc, axis=0))
        else:
            if abs(a)==1:
                dcc = dc
            else:
                # 1. Base Boxcar (spectral continuity)
                kernel = np.ones(abs(a)) / abs(a)
                # 2. Fix Symmetry for Even Orders
                if abs(a) % 2 == 0:
                    # Convolve with [0.5, 0.5] to fix 0.5-pixel shift
                    kernel = np.convolve(kernel, [0.5, 0.5])
                dcc = convolve1d(dc, kernel, axis=1, mode='constant')
            pad_len = abs(a)*(K-1)
            dc_p = np.zeros((K, M + pad_len, N))
            dc_p[:,:M] = dcc
            for i,r in enumerate(np.arange(K)-K//2):
                dc_p[i] = np.roll(dc_p[i], a*r, axis=0)
            projs.append(np.sum(dc_p, axis=0)[:M])
    
    if inf is True:
        dc_i = np.sum(dc, axis=1)
        return np.array(projs), dc_i
    else:
        return np.array(projs)


def forward_op_torch(
    true_intensity=None,
    true_doppler=None,
    true_linewidth=None,
    pixelated=False,
    spectral_orders=[0,-1,1],
    mask=None,
    device=None):
    """``torch``-differentiable counterpart of ``forward_op``: simulate
    noise-free slitless-imager measurements at the requested spectral
    orders from (optionally batched) 2D maps of intensity, Doppler shift,
    and line width.

    Accepts either unbatched 2D ``(H, W)`` inputs or batched 3D
    ``(N, H, W)`` inputs (auto-detected from ``true_intensity.shape``);
    unbatched inputs are promoted to a batch of size 1 internally and the
    leading batch dimension is squeezed back off the output before
    returning. For each requested spectral order ``a``, the order-0
    measurement is the (optionally masked) intensity map; for nonzero
    orders, each detector column of each batch element is treated
    independently and computed as a correlation (via ``torch.einsum``) of
    a per-column Gaussian line-spread kernel -- centered at
    ``a * doppler`` with width ``|a| * linewidth``, evaluated by
    ``gauss_torch``/``gauss_pix_torch`` over all pairwise pixel-index
    differences -- against the (masked) intensity along that column. Using
    ``torch`` operations throughout (including for the mask broadcast and
    Gaussian evaluation) keeps the computation differentiable end-to-end,
    which is required for the DPS guidance gradient
    ``∇_x ||y - A(x̂_0)||``.

    Args:
        true_intensity (torch.Tensor): 2D ``(H, W)`` or batched 3D
            ``(N, H, W)`` array of true intensity values. Determines
            whether the call is treated as batched (and hence the shape of
            ``mask``/the output).
        true_doppler (torch.Tensor): 2D or 3D array (matching
            ``true_intensity``'s batching) of true Doppler shifts, in
            units of pixels.
        true_linewidth (torch.Tensor): 2D or 3D array (matching
            ``true_intensity``'s batching) of true spectral line widths,
            in units of pixels.
        pixelated (bool): If True, use ``gauss_pix_torch`` (the analytic
            pixel-integrated Gaussian) as the line-spread profile instead
            of ``gauss_torch`` (impulse-sampled at the pixel midpoint).
            Defaults to False.
        spectral_orders (list[int]): List of integer diffraction orders to
            simulate measurements for; determines both which orders are
            computed and the ordering of the spectral-order axis of the
            returned tensor. Defaults to ``[0, -1, 1]``.
        mask (numpy.ndarray or torch.Tensor, optional): Binary mask
            applied multiplicatively to the intensity map before computing
            every order's measurement (1 = keep, 0 = exclude). For
            unbatched (2D) input it should have shape ``(H, W)``; for
            batched (3D) input it should have shape ``(H, W)`` and is
            broadcast (repeated) across the batch. If ``None``, an
            all-ones mask (no masking) is used. ``numpy`` masks are
            converted to ``torch.Tensor`` on the active ``device``
            automatically.
        device (torch.device, optional): Device to place intermediate and
            output tensors on. If ``None``, defaults to
            ``true_intensity.device``.

    Returns:
        torch.Tensor: ``measurements``. If the input was unbatched (2D),
        returns a 3D tensor of shape ``(len(spectral_orders), H, W)``
        (the leading batch dimension is squeezed off); if the input was
        batched (3D), returns a 4D tensor of shape
        ``(N, len(spectral_orders), H, W)``, with the spectral-order axis
        ordered the same as ``spectral_orders``.
    """
    gauss_func = gauss_pix_torch if pixelated else gauss_torch
    # device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device == None:
        # device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        device = true_intensity.device
    if len(true_intensity.shape) == 2:
        true_intensity = true_intensity[None]
        true_doppler = true_doppler[None]
        true_linewidth = true_linewidth[None]
        if mask is not None:
            mask = mask[None]
    else:
        if mask is not None:
            mask = np.repeat(mask[np.newaxis,:,:], len(true_intensity), axis=0)
        else:
            mask = torch.ones_like(true_intensity)

    if type(mask)!=type(true_intensity):
        mask = torch.from_numpy(mask).to(device=device, dtype=torch.float)

    k, aa, bb = true_intensity.shape
    out = torch.zeros((k,) + (len(spectral_orders),)+(aa,bb))
    out = out.to(device=device, dtype=torch.float)
    diffrange = torch.arange(aa)[None,None,:,None]-torch.arange(aa)[None,None,None,:]
    diffrange = diffrange.to(device=device, dtype=torch.float)
    # assume columns of detector are independent
    for z,a in enumerate(spectral_orders):
        a = torch.Tensor([a]).to(device=device, dtype=torch.float)
        if a == 0:
            out[:,z] = mask*true_intensity.clone()
            continue
        out[:,z] = torch.einsum(
            'lkij,lkj->lki',
            gauss_func(
                diffrange, 
                a*true_doppler.permute(0,2,1)[:,:,None,:], 
                torch.abs(a)*true_linewidth.permute(0,2,1)[:,:,None,:]
            ), 
            mask.permute(0,2,1) * true_intensity.permute(0,2,1)
        ).permute(0,2,1)
    if len(true_intensity.shape) == 2:
        return out[0]
    else:
        return out


class Source():
    """A lightweight container that holds a set of spectral source
    parameter maps -- intensity, Doppler velocity, and line width -- in a
    consistent unit convention, and provides a 3-panel visualization of
    them.

    The source parameters can be supplied either as a single pre-stacked
    ``param3d`` array/tensor of shape ``(..., 3, H, W)`` (the channels are
    then sliced out into ``inten``/``vel``/``width``) or as three separate
    ``inten``/``vel``/``width`` arrays (which are then stacked, using
    ``torch.stack`` or ``np.stack`` depending on whether ``inten`` is a
    ``torch.Tensor``, into ``self.param3d``). The ``pix`` flag records
    whether ``vel``/``width`` are expressed in pixel units (as required
    internally by the forward operators) or in physical units (km/s and
    Angstrom respectively, as used for display/analysis); ``Imager.topix``
    / ``Imager.frompix`` convert ``Source`` instances between the two
    conventions.

    Args:
        param3d (numpy.ndarray or torch.Tensor, optional): Pre-stacked
            array/tensor of shape ``(..., 3, H, W)`` whose channels 0, 1, 2
            are sliced out as ``inten``, ``vel``, ``width`` respectively.
            Takes precedence over individually-supplied ``inten``/``vel``/
            ``width`` when given.
        inten (numpy.ndarray or torch.Tensor, optional): Intensity map(s),
            used (together with ``vel``/``width``) when ``param3d`` is not
            supplied; also determines (via its type) whether the
            internally-built ``param3d`` is constructed with
            ``torch.stack`` or ``np.stack``.
        vel (numpy.ndarray or torch.Tensor, optional): Doppler velocity
            map(s), in units of pixels if ``pix`` is True, or km/s if
            ``pix`` is False.
        width (numpy.ndarray or torch.Tensor, optional): Spectral line
            width map(s), in units of pixels if ``pix`` is True, or
            Angstrom if ``pix`` is False.
        rest_wavelength (float): Rest (lab-frame) wavelength of the
            spectral line of interest, in Angstrom, used by
            ``Imager.topix``/``frompix`` for physical<->pixel velocity
            conversions. Defaults to ``195.117937907451`` (Fe XII 195
            line).
        pix (bool): True if ``vel``/``width`` (whether supplied directly or
            via ``param3d``) are expressed in pixel units; False if they
            are in physical units (km/s, Angstrom). Defaults to False.

    Attributes:
        rest_wavelength (float): Rest wavelength in Angstrom, as supplied.
        inten (numpy.ndarray or torch.Tensor): Intensity map(s).
        vel (numpy.ndarray or torch.Tensor): Doppler velocity map(s), in
            the unit convention recorded by ``pix``.
        width (numpy.ndarray or torch.Tensor): Spectral line width map(s),
            in the unit convention recorded by ``pix``.
        param3d (numpy.ndarray or torch.Tensor): Stacked array/tensor of
            shape ``(..., 3, H, W)`` combining ``inten``, ``vel``, and
            ``width`` along a new leading-of-the-last-two-dims channel
            axis.
        pix (bool): Whether ``vel``/``width`` are in pixel units (True) or
            physical units (False).
    """
    def __init__(
        self,
        *,
        param3d=None,
        inten=None,
        vel=None,
        width=None,
        rest_wavelength=195.117937907451,
        pix=False
    ):
        """Initialize a ``Source`` from either a pre-stacked ``param3d``
        array/tensor or separate ``inten``/``vel``/``width`` maps,
        recording the rest wavelength and unit convention.

        Args:
            param3d (numpy.ndarray or torch.Tensor, optional): See class
                docstring; if given, ``inten``/``vel``/``width`` are
                derived from its channels 0/1/2 and any directly-supplied
                values for those parameters are ignored.
            inten (numpy.ndarray or torch.Tensor, optional): Intensity
                map(s); used when ``param3d`` is ``None``.
            vel (numpy.ndarray or torch.Tensor, optional): Doppler
                velocity map(s); used when ``param3d`` is ``None``.
            width (numpy.ndarray or torch.Tensor, optional): Line width
                map(s); used when ``param3d`` is ``None``.
            rest_wavelength (float): Rest wavelength in Angstrom, stored
                as ``self.rest_wavelength``. Defaults to
                ``195.117937907451``.
            pix (bool): Whether ``vel``/``width`` are in pixel units
                (True) or physical units (False), stored as ``self.pix``.
                Defaults to False.

        Returns:
            None: Initializes the instance attributes described in the
            class docstring (``rest_wavelength``, ``inten``, ``vel``,
            ``width``, ``param3d``, ``pix``); does not return a value.
        """
        self.rest_wavelength = rest_wavelength
        if param3d is not None:
            self.param3d = param3d
            self.inten = param3d[...,0,:,:]
            self.vel = param3d[...,1,:,:]
            self.width = param3d[...,2,:,:]
        else:
            self.inten = inten
            self.vel = vel
            self.width = width
            stack = torch.stack if type(self.inten)==torch.Tensor else np.stack
            self.param3d = stack((inten, vel, width))
        self.pix = pix
    def plot(self, title='', idx=0, ssims=None, rmses=None, psnrs=None):
        """Render a 3-panel ``imshow`` figure of the source's intensity,
        velocity, and line-width maps, with axis titles annotated by unit
        convention and (optionally) per-channel quality metrics.

        Converts ``torch.Tensor`` data to ``numpy`` for plotting, selects
        batch element ``idx`` if the maps are 3D (batched), builds axis
        titles whose unit suffix depends on ``self.pix`` (pixels vs.
        km/s / Angstrom), appends any of the supplied per-channel
        ``ssims``/``rmses``/``psnrs`` metric triples to the corresponding
        titles, and displays intensity/velocity/width with ``'hot'``,
        ``'seismic'``, and ``'plasma'`` colormaps respectively (each with
        its own colorbar). The figure is shown interactively unless the
        active ``matplotlib`` backend is ``'agg'``.

        Args:
            title (str): Overall figure suptitle. Defaults to ``''``.
            idx (int): Batch index to select when ``inten``/``vel``/
                ``width`` are 3D (batched) arrays; ignored for 2D
                (unbatched) data. Defaults to 0.
            ssims (Sequence[float], optional): Per-channel SSIM values
                ``(ssim_int, ssim_vel, ssim_width)`` to append to the
                respective panel titles. If ``None``, SSIM is omitted.
            rmses (Sequence[float], optional): Per-channel RMSE values
                ``(rmse_int, rmse_vel, rmse_width)`` to append to the
                respective panel titles. If ``None``, RMSE is omitted.
            psnrs (Sequence[float], optional): Per-channel PSNR values
                ``(psnr_int, psnr_vel, psnr_width)`` to append to the
                respective panel titles. If ``None``, PSNR is omitted.

        Returns:
            tuple[matplotlib.figure.Figure, numpy.ndarray]: ``(fig, ax)``,
            the created figure and its array of 3 axes (intensity,
            velocity, width panels, in that order).
        """
        if type(self.inten)==torch.Tensor:
            inten, vel, width = self.inten.cpu().numpy(), self.vel.cpu().numpy(), self.width.cpu().numpy()
        else:
            inten, vel, width = self.inten, self.vel, self.width
        if len(inten.shape) == 3:
            inten, vel, width = inten[idx], vel[idx], width[idx]
        str_int = 'Intensity'
        str_vel = 'Velocity [pix]' if self.pix else 'Velocity [km/s]'
        str_width = 'Linewidth [pix]' if self.pix else 'Linewidth [A]'
        for name, field in zip(('SSIM', 'RMSE', 'PSNR'),(ssims, rmses, psnrs)):
            if field is None:
                continue
            str_int += '\n {}: {:.3f}'.format(name, field[0])
            str_vel += '\n {}: {:.3f}'.format(name, field[1])
            str_width += '\n {}: {:.3f}'.format(name, field[2])
        fig, ax = plt.subplots(1,3, figsize=(15,5))
        plt.suptitle(title)
        i0=ax[0].imshow(inten, cmap='hot')
        ax[0].set_title(str_int)
        fig.colorbar(i0, ax=ax[0])
        i1=ax[1].imshow(vel, cmap='seismic')
        fig.colorbar(i1, ax=ax[1])
        ax[1].set_title(str_vel)
        i2=ax[2].imshow(width, cmap='plasma')
        fig.colorbar(i2, ax=ax[2])
        ax[2].set_title(str_width)
        plt.tight_layout()
        if matplotlib.get_backend().lower() != 'agg':
            plt.show()
        return fig, ax

class Imager():
    """The class that holds an imaging instrument's geometric/spectral
    configuration and provides the unit-conversion and forward-simulation
    machinery used to turn a physical-unit ``Source`` into simulated
    (optionally noisy) slitless measurements.

    An ``Imager`` couples a detector geometry (pixel size, dispersion) to
    a set of diffraction orders and measurement-simulation options
    (pixelation, masking, noise model). Its core responsibilities are: (1)
    converting ``Source`` parameter maps between physical units (km/s,
    Angstrom) and the pixel units required by the forward operators
    (``topix``/``frompix``), and (2) simulating noise-free or noisy
    measurements from a (converted) source via ``forward_op``/
    ``get_measurements``, optionally using the tomographic 3D forward
    model. ``plot`` visualizes the most recently simulated measurement set.

    Args:
        pixel_size (float): Detector pixel size, in micrometers
            (um/pixel). Defaults to 13.5.
        dispersion (float): Imager dispersion, in micrometers per
            milli-Angstrom (um/mA). Used to derive ``dispersion_scale``
            when the latter is not given directly. Defaults to ``1/1.65``.
        dispersion_scale (float, optional): Dispersion scale, in
            milli-Angstrom per pixel (and stored, after the constructor's
            internal unit handling, as Angstrom/pixel in
            ``self.dispersion_scale``). If given, it takes precedence over
            ``dispersion`` (which is then back-derived from it); if
            ``None``, it is computed from ``pixel_size`` and
            ``dispersion``. Defaults to ``None``.
        mid_wavelength (float): Wavelength corresponding to the detector's
            central pixel along the dispersion direction, in Angstrom.
            Used by ``topix``/``frompix`` to convert between absolute
            wavelength and pixel offset. Defaults to 195.119.
        instrument_psf (numpy.ndarray, optional): 2D instrument
            point-spread function to be convolved with the simulated
            measurements. **Not implemented** -- stored but currently
            unused by any forward-simulation path.
        spectral_orders (list[int]): List of integer diffraction orders to
            simulate measurements for; determines both which orders are
            computed and the number/ordering of measurement planes.
            Defaults to ``[0, -1, 1]``.
        pixelated (bool): If True, forward simulations integrate the
            Gaussian spectral-line profile over each pixel
            (``gauss_pix``/``gauss_pix_torch``) instead of sampling it at
            the pixel midpoint (``gauss``/``gauss_torch``). Defaults to
            False.
        mask (numpy.ndarray, optional): Binary detector validity mask
            applied multiplicatively to the intensity before simulating
            measurements (forwarded to ``forward_op``/``forward_op_torch``
            as the ``mask`` argument). Defaults to ``None``.
        dbsnr (float, optional): Default signal-to-noise ratio (in dB)
            used by ``add_noise`` when simulating noisy measurements, if
            not overridden per-call. Defaults to ``None``.
        max_count (int, optional): Default maximum photon-count level for
            Poisson-noise simulation (forwarded to ``add_noise``), if not
            overridden per-call. Defaults to ``None``.
        avg_count (int, optional): Default average photon-count level for
            Poisson-noise simulation (forwarded to ``add_noise``), if not
            overridden per-call. Defaults to ``None``.
        noise_model (str, optional): Default noise model
            (``'Gaussian'``/``'Poisson'``) used by ``add_noise`` when
            simulating noisy measurements, if not overridden per-call.
            Defaults to ``None``.
        meas (numpy.ndarray or torch.Tensor, optional): Pre-computed
            measurement array to initialize ``self.meas3dar`` and
            ``self.meas3dar_nn`` directly with (e.g. real/loaded
            measurements rather than simulated ones), bypassing
            ``get_measurements``. Defaults to ``None``.
        intenscale (float): Scalar applied to intensity when converting
            between physical and pixel-unit ``Source`` representations
            (``topix`` divides by it, ``frompix`` multiplies by it),
            allowing the pixel-unit intensity scale used internally by the
            forward operators to differ from the physical-unit scale.
            Defaults to 1.

    Attributes:
        pixel_size (float): Detector pixel size, in micrometers.
        mid_wavelength (float): Central-pixel wavelength, in Angstrom.
        dispersion_scale (float): Dispersion scale, in Angstrom/pixel
            (derived from ``pixel_size``/``dispersion``, or overridden by
            an explicitly-given ``dispersion_scale``).
        dispersion (float): Imager dispersion, in micrometers per
            milli-Angstrom (back-derived from ``dispersion_scale`` when the
            latter is given explicitly).
        spectral_orders (list[int]): Diffraction orders to simulate.
        pixelated (bool): Whether forward simulations use the
            pixel-integrated Gaussian profile.
        mask, dbsnr, max_count, avg_count, noise_model: Stored defaults
            for masking and noise simulation, as supplied to the
            constructor.
        intenscale (float): Intensity scale factor used in unit
            conversions.
        srpix (Source): A ``Source`` instance holding the most recently
            converted/used source parameters in pixel units (created by
            ``topix`` or ``get_measurements``).
        srphy (Source): A ``Source`` instance holding the most recently
            converted source parameters in physical units (created by
            ``frompix``).
        datacube (numpy.ndarray): The synthesized 3D spectral data cube
            (set only when ``get_measurements(tomo=True)`` is used).
        meas3dar (numpy.ndarray or torch.Tensor): 3D array/tensor of the
            (possibly noisy) simulated measurements, ordered the same as
            ``spectral_orders``.
        meas3dar_nn (numpy.ndarray or torch.Tensor): The noise-free
            ("no noise") version of ``meas3dar``, saved before
            ``add_noise`` is applied.
    """
    def __init__(
        self,
        *,
        pixel_size=13.5, # um/pixel
        dispersion=1/1.65, # um/mA
        dispersion_scale=None, # A/pixel
        mid_wavelength=195.119, # A - wavelength of the mid-point of the detector
        instrument_psf=None,
        spectral_orders=[0,-1,1],
        pixelated=False,
        mask=None,
        dbsnr=None,
        max_count=None,
        avg_count=None,
        noise_model=None,
        meas=None,
        intenscale=1
    ):
        """Initialize the imager's geometric/spectral configuration and
        store the default measurement-simulation options.

        Computes ``self.dispersion_scale`` from ``pixel_size`` and
        ``dispersion`` (``pixel_size / dispersion / 1e3``) by default, or
        -- when ``dispersion_scale`` is explicitly given -- uses it
        directly and back-derives ``self.dispersion`` from it instead. If
        ``meas`` is supplied, both ``self.meas3dar`` and
        ``self.meas3dar_nn`` are initialized to it (allowing the instance
        to be used purely as a measurement container/converter without
        running ``get_measurements``).

        Args:
            See class docstring for the full description of every
            parameter (``pixel_size``, ``dispersion``,
            ``dispersion_scale``, ``mid_wavelength``, ``instrument_psf``,
            ``spectral_orders``, ``pixelated``, ``mask``, ``dbsnr``,
            ``max_count``, ``avg_count``, ``noise_model``, ``meas``,
            ``intenscale``).

        Returns:
            None: Initializes the instance attributes described in the
            class docstring; does not return a value.
        """
        self.pixel_size = pixel_size
        self.mid_wavelength = mid_wavelength
        self.dispersion_scale = pixel_size / dispersion / 1e3
        if dispersion_scale is not None:
            self.dispersion_scale = dispersion_scale
            self.dispersion = pixel_size / dispersion_scale / 1e3
        self.spectral_orders = spectral_orders
        self.pixelated = pixelated
        self.mask = mask
        self.dbsnr = dbsnr
        self.max_count = max_count
        self.avg_count = avg_count
        self.noise_model = noise_model
        if meas is not None:
            self.meas3dar = meas
            self.meas3dar_nn = meas
        self.intenscale=intenscale

    def topix(self, source, width_unit='A', array=False):
        """Convert a physical-unit source representation (velocity in
        km/s, width in Angstrom or km/s) to the pixel-unit representation
        required internally by the forward operators, either as a
        ``Source`` object or as a raw stacked array/tensor.

        The conversion chain is: compute the absolute (Doppler-shifted)
        wavelength of the line from its rest wavelength and physical
        velocity (``actual_wave = rest_cen * (1 + vel / c)``), then express
        it as a pixel offset relative to the detector's central wavelength
        (``(actual_wave - mid_wavelength) / dispersion_scale``); line width
        is divided by ``dispersion_scale`` (after first converting from
        km/s to Angstrom, if ``width_unit == 'km/s'``, via
        ``width * rest_cen / c``); intensity is divided by
        ``self.intenscale``.

        When ``array`` is False (the default), ``source`` must be a
        ``Source`` instance with ``pix == False``; a new ``Source`` with
        ``pix=True`` is built from the converted maps, stored as
        ``self.srpix``, and returned. When ``array`` is True, ``source``
        is instead a raw ``(..., 3, H, W)`` ``numpy.ndarray`` or
        ``torch.Tensor`` of physical-unit parameters (channels
        ``intensity, velocity[km/s], width[width_unit]``); the same
        conversion is applied channel-wise (via clone/copy + in-place
        slicing) and the converted array/tensor is returned directly. This
        array path uses only affine operations, so it remains
        differentiable for ``torch.Tensor`` inputs and can sit inside an
        autograd graph (e.g. the DPS guidance forward operator). It
        mirrors ``frompix(array=True)`` and is its functional inverse.

        Args:
            source (Source or numpy.ndarray or torch.Tensor): When
                ``array`` is False, a ``Source`` instance with
                ``pix == False`` (physical-unit velocity/width). When
                ``array`` is True, a raw ``(..., 3, H, W)`` array/tensor of
                physical-unit ``(intensity, velocity[km/s],
                width[width_unit])`` parameters.
            width_unit (str): Unit of the input line width -- ``'A'``
                (Angstrom, used as-is) or ``'km/s'`` (converted to
                Angstrom via the rest-wavelength-based Doppler relation
                before dividing by ``dispersion_scale``). Defaults to
                ``'A'``.
            array (bool): If False, operate on (and return) a ``Source``
                object, also caching it as ``self.srpix``. If True,
                operate on (and return) a raw stacked array/tensor without
                touching ``self.srpix``. Defaults to False.

        Returns:
            Source or numpy.ndarray or torch.Tensor: When ``array`` is
            False, the newly-created pixel-unit ``Source`` (``pix=True``),
            also stored as ``self.srpix``. When ``array`` is True, a
            cloned/copied array/tensor of the same shape and type as
            ``source`` with all three channels converted to pixel units.

        Raises:
            AssertionError: If ``array`` is False and ``source.pix`` is
                already True (the source is already in pixel units).
        """
        if array == False:
            assert source.pix == False, "Source object is already in pixel dimensions"

            rest_cen = getattr(source, 'rest_wavelength', 195.117937907451)
            # Absolute wavelength of the shifted line
            actual_wave = rest_cen * (1 + source.vel / SPEED_OF_LIGHT)
            # Pixel shift relative to the array's central wavelength
            vel_pix = (actual_wave - getattr(self, 'mid_wavelength', 195.119)) / self.dispersion_scale
            self.srpix = Source(
                inten=source.inten/self.intenscale,
                vel=vel_pix,
                width=source.width/self.dispersion_scale,
                rest_wavelength=rest_cen,
                pix=True
            )
            return self.srpix
        else:
            out = source.clone() if type(source)==torch.Tensor else source.copy()
            out[...,0,:,:] /= self.intenscale

            wave_cen = getattr(self, 'mid_wavelength', 195.119)
            rest_cen = getattr(self.srpix, 'rest_wavelength', 195.117937907451) if hasattr(self, 'srpix') else 195.117937907451

            actual_wave = rest_cen * (1 + out[...,1,:,:] / SPEED_OF_LIGHT)
            out[...,1,:,:] = (actual_wave - wave_cen) / self.dispersion_scale

            if width_unit == 'km/s':
                out[...,2,:,:] *= rest_cen / SPEED_OF_LIGHT  # km/s -> A
            out[...,2,:,:] /= self.dispersion_scale

            return out

    def frompix(self, source, width_unit='A', array=False):
        """Convert a pixel-unit source representation (velocity and width
        in pixels, as used internally by the forward operators) to a
        physical-unit representation (velocity in km/s, width in Angstrom
        or km/s), either as a ``Source`` object or as a raw stacked
        array/tensor. This is the functional inverse of ``topix``.

        The conversion chain is: recover the absolute wavelength from the
        pixel offset and the detector's central wavelength
        (``actual_wave = mid_wavelength + vel_pix * dispersion_scale``),
        then convert it to a physical Doppler velocity relative to the
        rest wavelength (``vel_phy = c * (actual_wave - rest_cen) /
        rest_cen``); line width is multiplied by ``dispersion_scale`` to
        get Angstrom (and further multiplied by ``c / rest_cen`` to get
        km/s if ``width_unit == 'km/s'``); intensity is multiplied by
        ``self.intenscale``.

        When ``array`` is False (the default), ``source`` must be a
        ``Source`` instance with ``pix == True``; a new ``Source`` with
        ``pix=False`` is built from the converted maps, stored as
        ``self.srphy``, and returned. When ``array`` is True, ``source``
        is instead a raw ``(..., 3, H, W)`` ``numpy.ndarray`` or
        ``torch.Tensor`` of pixel-unit parameters; the same conversion is
        applied channel-wise (via clone/copy + in-place slicing) and the
        converted array/tensor is returned directly. This array path uses
        only affine operations and so remains differentiable for
        ``torch.Tensor`` inputs, mirroring ``topix(array=True)``.

        Args:
            source (Source or numpy.ndarray or torch.Tensor): When
                ``array`` is False, a ``Source`` instance with
                ``pix == True`` (pixel-unit velocity/width). When
                ``array`` is True, a raw ``(..., 3, H, W)`` array/tensor of
                pixel-unit ``(intensity, velocity, width)`` parameters.
            width_unit (str): Desired unit of the output line width --
                ``'A'`` (Angstrom, the direct result of multiplying by
                ``dispersion_scale``) or ``'km/s'`` (additionally
                multiplied by ``c / rest_wavelength``). Defaults to
                ``'A'``.
            array (bool): If False, operate on (and return) a ``Source``
                object, also caching it as ``self.srphy``. If True,
                operate on (and return) a raw stacked array/tensor without
                touching ``self.srphy``. Defaults to False.

        Returns:
            Source or numpy.ndarray or torch.Tensor: When ``array`` is
            False, the newly-created physical-unit ``Source``
            (``pix=False``), also stored as ``self.srphy``. When ``array``
            is True, a cloned/copied array/tensor of the same shape and
            type as ``source`` with all three channels converted to
            physical units.

        Raises:
            AssertionError: If ``array`` is False and ``source.pix`` is
                already False (the source is already in physical units).
        """
        if array==False:
            assert source.pix == True, "Source object is already in physical dimensions"
            rest_cen = getattr(source, 'rest_wavelength', 195.117937907451)
            # Wavelength of the shifted line based on pixel position
            actual_wave = getattr(self, 'mid_wavelength', 195.119) + source.vel * self.dispersion_scale
            # Velocity relative to the rest wavelength
            vel_phy = SPEED_OF_LIGHT * (actual_wave - rest_cen) / rest_cen
            
            width_phy = source.width * self.dispersion_scale
            if width_unit == 'km/s':
                width_phy *= SPEED_OF_LIGHT / rest_cen
            self.srphy = Source(
                inten=source.inten*self.intenscale,
                vel=vel_phy,
                width=width_phy,
                rest_wavelength=rest_cen,
                pix=False
            )
            return self.srphy
        else:
            out = source.clone() if type(source)==torch.Tensor else source.copy()
            out[...,0,:,:]*=self.intenscale
            
            wave_cen = getattr(self, 'mid_wavelength', 195.119)
            rest_cen = getattr(self.srpix, 'rest_wavelength', 195.117937907451) if hasattr(self, 'srpix') else 195.117937907451
            
            actual_wavelengths = wave_cen + out[...,1,:,:] * self.dispersion_scale
            out[...,1,:,:] = SPEED_OF_LIGHT * (actual_wavelengths - rest_cen) / rest_cen
            
            out[...,2,:,:] *= self.dispersion_scale
            if width_unit=='km/s':
                out[...,2,:,:] *= SPEED_OF_LIGHT / rest_cen
                
            return out

    def forward_op(self, inten, vel, width):
        """Apply the (non-tomographic) noise-free forward operator to a
        set of pixel-unit ``(intensity, velocity, width)`` maps using this
        imager's configured spectral orders, pixelation, and mask.

        Dispatches to ``forward_op_torch`` if ``inten`` is a
        ``torch.Tensor`` (preserving differentiability for use inside an
        autograd graph, e.g. DPS guidance), or to the ``numpy``-based
        ``forward_op`` module function otherwise, forwarding
        ``self.spectral_orders``, ``self.pixelated``, and ``self.mask``.
        Note that the inputs are expected to already be in pixel units
        (use ``topix``/``Source.pix`` to convert physical-unit sources
        first); this is a thin convenience wrapper distinct from
        ``get_measurements`` in that it does not perform unit conversion,
        noise simulation, or attribute caching.

        Args:
            inten (numpy.ndarray or torch.Tensor): Intensity map(s),
                2D ``(H, W)`` or batched 3D ``(N, H, W)``; its type
                determines whether ``forward_op`` or ``forward_op_torch``
                is used.
            vel (numpy.ndarray or torch.Tensor): Doppler velocity map(s)
                in pixel units, matching ``inten``'s shape/batching.
            width (numpy.ndarray or torch.Tensor): Spectral line width
                map(s) in pixel units, matching ``inten``'s
                shape/batching.

        Returns:
            numpy.ndarray or torch.Tensor: The simulated noise-free
            measurement array/tensor for ``self.spectral_orders``, with
            shape and batching as described in ``forward_op``/
            ``forward_op_torch``'s ``Returns`` sections.
        """

        fwd_op = forward_op_torch if type(inten)==torch.Tensor else forward_op

        return fwd_op(
            true_intensity=inten,
            true_doppler=vel,
            true_linewidth=width,
            spectral_orders=self.spectral_orders,
            pixelated=self.pixelated,
            mask=self.mask
        )

    def get_measurements(
        self,
        sources=None,
        tomo=False,
        dbsnr=None,
        max_count=None,
        avg_count=None,
        noise_model=None,
        no_noise=None
    ):
        """Simulate (and cache as instance attributes) noise-free and
        noisy measurements for a given source, using either the direct
        correlation-based forward model or the tomographic 3D forward
        model, with this imager's configured spectral orders and noise
        defaults (each individually overridable per call).

        If ``sources`` is ``None``, the imager's previously-converted
        pixel-unit source ``self.srpix`` is reused. Otherwise, ``sources``
        is converted to pixel units via ``self.topix`` if it is in
        physical units (``sources.pix == False``), or adopted directly as
        ``self.srpix`` if it is already in pixel units. Any of
        ``dbsnr``/``max_count``/``avg_count``/``noise_model`` left as
        ``None`` fall back to the corresponding instance default
        (``self.dbsnr`` etc.).

        When ``tomo`` is True, a 3D spectral data cube is synthesized from
        ``self.srpix.param3d`` via ``datacube_generator`` (with
        ``lamdim=21``, cached as ``self.datacube``) and projected through
        ``forward_op_tomo_3d`` at ``self.spectral_orders`` to obtain
        ``self.meas3dar``. When ``tomo`` is False, the direct
        correlation-based forward model (``forward_op_torch`` for
        ``torch.Tensor`` sources, ``forward_op`` for ``numpy`` sources) is
        applied to ``self.srpix``'s intensity/velocity/width maps with
        ``self.spectral_orders``, ``self.pixelated``, and ``self.mask``.

        In both cases, the noise-free result is first cached as
        ``self.meas3dar_nn`` (cloned/copied to decouple it from subsequent
        in-place noise application), then noise is applied via
        ``add_noise`` (using the resolved ``dbsnr``/``max_count``/
        ``avg_count``/``noise_model``/``no_noise`` values) and the result
        is cached as ``self.meas3dar``, which is also returned.

        Args:
            sources (Source, optional): A ``Source`` instance holding the
                source parameters to simulate measurements from, in either
                physical or pixel units (converted to pixel units
                automatically if needed). If ``None``, reuses
                ``self.srpix``. Defaults to ``None``.
            tomo (bool): If True, simulate measurements via the
                tomographic 3D forward model (``datacube_generator`` +
                ``forward_op_tomo_3d``); if False, use the direct
                correlation-based forward model
                (``forward_op``/``forward_op_torch``). Defaults to False.
            dbsnr (float, optional): Signal-to-noise ratio (dB) to use for
                this call's noise simulation; overrides ``self.dbsnr`` if
                given. Defaults to ``None`` (use instance default).
            max_count (int, optional): Maximum photon-count level for
                Poisson noise; overrides ``self.max_count`` if given.
                Defaults to ``None`` (use instance default).
            avg_count (int, optional): Average photon-count level for
                Poisson noise; overrides ``self.avg_count`` if given.
                Defaults to ``None`` (use instance default).
            noise_model (str, optional): Noise model
                (``'Gaussian'``/``'Poisson'``) to use for this call;
                overrides ``self.noise_model`` if given. Defaults to
                ``None`` (use instance default).
            no_noise (bool, optional): Forwarded to ``add_noise``; if
                True, returns the clean (noise-free) measurement as
                ``self.meas3dar`` regardless of the resolved noise
                settings. Defaults to ``None``.

        Returns:
            numpy.ndarray or torch.Tensor: ``self.meas3dar``, the
            (possibly noisy) simulated measurement array/tensor, with
            shape/ordering following ``self.spectral_orders`` (and, for
            the tomographic path, ``forward_op_tomo_3d``'s output
            convention).
        """
        if sources==None:
            sources = self.srpix
        if sources.pix == False:
            self.topix(sources)
        else:
            self.srpix = sources
        
        if dbsnr is None:
            dbsnr = self.dbsnr
        if max_count is None:
            max_count = self.max_count
        if avg_count is None:
            avg_count = self.avg_count
        if noise_model is None:
            noise_model = self.noise_model

        if tomo is True:
            fwd_op = forward_op_tomo_3d
            self.datacube = datacube_generator(self.srpix.param3d, lamdim=21)
            self.meas3dar = fwd_op(
                self.datacube, orders=self.spectral_orders
            )
        else:
            fwd_op = forward_op_torch if type(sources.inten)==torch.Tensor else forward_op

            self.meas3dar = fwd_op(
                true_intensity=self.srpix.inten,
                true_doppler=self.srpix.vel,
                true_linewidth=self.srpix.width,
                spectral_orders=self.spectral_orders,
                pixelated=self.pixelated,
                mask=self.mask
            )

        self.meas3dar_nn = self.meas3dar.clone() if type(sources.inten)==torch.Tensor else self.meas3dar.copy()
        self.meas3dar = add_noise(
            self.meas3dar, dbsnr=dbsnr, max_count=max_count, avg_count=avg_count, 
            noise_model=noise_model, no_noise=no_noise
        )
        
        return self.meas3dar

    def plot(self, title='', noise=True):
        """Display the most recently simulated measurement planes, one
        panel per configured spectral order, as ``imshow`` images with the
        ``'hot'`` colormap and individual colorbars.

        Selects between the noisy (``self.meas3dar``) and noise-free
        (``self.meas3dar_nn``) measurement arrays according to ``noise``
        (falling back to the noisy array if the noise-free one is not
        available), and labels each panel with its corresponding
        diffraction order from ``self.spectral_orders``.

        Args:
            title (str): Overall figure suptitle. Defaults to ``''``.
            noise (bool): If True, plot the noisy measurements
                (``self.meas3dar``); if False, plot the noise-free
                measurements (``self.meas3dar_nn``) when available
                (falling back to ``self.meas3dar`` if ``meas3dar_nn`` has
                not been set, e.g. because ``get_measurements`` has not
                been called). Defaults to True.

        Returns:
            None: Displays the figure interactively via ``plt.show()``;
            does not return the figure/axes (unlike ``Source.plot``).
        """
        fig, ax = plt.subplots(1,len(self.spectral_orders), figsize=(15,5))
        plt.suptitle(title)
        for i,a in enumerate(self.spectral_orders):
            if (noise==False) and hasattr(self, 'meas3dar_nn'):
                im=ax[i].imshow(self.meas3dar_nn[i], cmap='hot')
            else:
                im=ax[i].imshow(self.meas3dar[i], cmap='hot')
            ax[i].set_title('Order {}'.format(a))
            fig.colorbar(im, ax=ax[i])
        plt.tight_layout()
        plt.show()

def add_noise(signal, dbsnr=None, max_count=None, avg_count=None, noise_model='Gaussian', no_noise=False):
    """Add synthetic Gaussian or Poisson noise to a (clean) signal at a
    specified level, supporting both ``numpy`` arrays and ``torch``
    tensors transparently.

    ``torch.Tensor`` inputs are converted to ``numpy`` for the actual
    noise generation (``numpy.random.normal``/``numpy.random.poisson``,
    computed per-image over the trailing two axes via
    ``axis=(-1, -2)``) and converted back to a tensor on the original
    device/dtype before returning, so the function can be used uniformly
    regardless of the signal's type. For the Gaussian model, the per-image
    noise standard deviation is derived from the signal's variance and the
    requested ``dbsnr``: ``std_noise = sqrt(var_sig / 10**(dbsnr/10))``.
    For the Poisson model, the signal is first rescaled to a target count
    level -- governed by ``max_count`` (peak-normalized), ``avg_count``
    (mean-normalized), or, if neither is given, an average brightness
    derived from ``dbsnr`` (``(10**(dbsnr/20))**2``, mean-normalized) --
    then ``numpy.random.poisson`` is applied and the result rescaled back.
    If ``avg_count`` and ``max_count`` are both ``None`` and the model is
    Poisson, ``avg_count`` is set to ``dbsnr**2`` before dispatch.

    Args:
        signal (numpy.ndarray or torch.Tensor): Noise-free input signal,
            with the trailing two axes treated as the per-image spatial
            dimensions over which noise statistics (variance, mean, max)
            are computed.
        dbsnr (float, optional): Target signal-to-noise ratio, in dB. For
            the Gaussian model, defined as the ratio (in dB) of the
            signal's variance to the noise variance. For the Poisson
            model, used (when ``max_count``/``avg_count`` are not given)
            as a proxy for the average per-pixel SNR, where a pixel's SNR
            is the square root of its (Poisson-distributed) value; also
            used as the fallback ``avg_count = dbsnr**2`` when no count
            level is otherwise specified. Required unless ``no_noise`` is
            True or ``noise_model`` is ``None``.
        max_count (int, optional): If given (Poisson model only), rescales
            the signal so its per-image maximum equals ``max_count`` before
            drawing Poisson samples, then rescales back. Takes precedence
            over ``avg_count``. Defaults to ``None``.
        avg_count (int, optional): If given (Poisson model only, and
            ``max_count`` is ``None``), rescales the signal so its
            per-image mean equals ``avg_count`` before drawing Poisson
            samples, then rescales back. Defaults to ``None``.
        noise_model (str, optional): Noise model to apply -- ``'Gaussian'``
            or ``'Poisson'`` (case-insensitive). If ``None``, the signal is
            returned unchanged (equivalent to ``no_noise=True``). Defaults
            to ``'Gaussian'``.
        no_noise (bool): If True, return ``signal`` unchanged without
            computing or applying any noise. Defaults to False.

    Returns:
        numpy.ndarray or torch.Tensor: The noisy version of ``signal``,
        with the same type, shape, device, and dtype as the input (for
        ``torch.Tensor`` inputs, the ``numpy``-computed result is
        converted back via ``torch.from_numpy(...).to(device=...,
        dtype=...)``); or ``signal`` itself, unchanged, if ``no_noise`` is
        True or ``noise_model`` is ``None``.

    Raises:
        AssertionError: If ``noise_model`` is given but is neither
            ``'gaussian'`` nor ``'poisson'`` (case-insensitive).
    """
    if no_noise is True or noise_model is None:
        return signal
    assert noise_model.lower() in ('gaussian', 'poisson'), "invalid noise model"
    if noise_model.lower() == 'poisson' and max_count is None and avg_count is None:
        avg_count = dbsnr**2

    sig = signal.cpu().numpy() if type(signal)==torch.Tensor else signal

    if noise_model.lower() == 'gaussian':
        var_sig = np.var(sig, axis=(-1,-2), keepdims=True)
        std_noise = (var_sig / 10**(dbsnr / 10))**0.5
        out = np.random.normal(sig, std_noise)
    elif noise_model.lower() == 'poisson':
        if max_count is not None:
            scalar = max_count / np.max(sig, axis=(-1,-2), keepdims=True)
            sig_scaled = sig * scalar
            # print('SNR:{}'.format(np.sqrt(sig_scaled.mean())))
            out = np.random.poisson(sig_scaled) / scalar
        elif avg_count is not None:
            scalar = avg_count / np.mean(sig, axis=(-1,-2), keepdims=True)
            sig_scaled = sig * scalar
            out = np.random.poisson(sig_scaled) / scalar
        else:
            avg_brightness = 10**(dbsnr / 20)**2
            scalar = avg_brightness / sig.mean(axis=(-1,-2), keepdims=True)
            sig_scaled = sig * scalar
            out = np.random.poisson(sig_scaled) / scalar

    if type(signal)==torch.Tensor:
        out = torch.from_numpy(out).to(device=signal.device, dtype=signal.dtype)

    return out

