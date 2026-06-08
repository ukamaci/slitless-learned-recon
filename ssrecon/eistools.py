# 2026-01-20
# Ulas Kamaci

import copy
import numpy as np
from joblib import Parallel, delayed
from eispac.extern.mpfit import mpfit
import eispac.core.fitting_functions as fit_fns
from eispac.core.scale_guess import scale_guess
from scipy.interpolate import interp1d
from ssrecon.forward import Source
import matplotlib.pyplot as plt
from eispac.core.eiscube import EISCube
import os, shutil, subprocess

WAVELENGTH = 195.119
DISPERSION_SCALE = 22.275

def _worker_fit_chunk(args):
    """Worker function for parallel multi-Gaussian spectral fitting,
    dispatched (one call per detector row) by ``fit_spectra_joblib`` /
    ``mart_fit_spectra_joblib`` via ``joblib.Parallel``.

    Fits every spectrum in one row of pixels with ``mpfit`` against the
    EISPAC template's multi-Gaussian-plus-background model, after rescaling
    the initial parameter guess per-pixel via ``scale_guess``. Pixels with
    too few valid (positive-error, in-window) wavelength samples are skipped
    and marked with eispac's "not enough data" status code (-1); pixels
    where the fit does not converge (``status <= 0``) are left at their
    zero-initialized ``out_params``/``out_perror``.

    Args:
        args (tuple): A 6-tuple ``(wave_row, int_row, err_row, template,
            parinfo, min_points)`` packed by the caller for one
            ``joblib.delayed`` task:

            * ``wave_row`` (numpy.ndarray): Wavelength values, shape
              ``(n_pixels, n_wave)``.
            * ``int_row`` (numpy.ndarray): Intensity (data) values, shape
              ``(n_pixels, n_wave)``.
            * ``err_row`` (numpy.ndarray): 1-sigma uncertainties, shape
              ``(n_pixels, n_wave)``; non-positive entries mark
              invalid/masked samples.
            * ``template`` (dict): EISPAC template dict (``tmplt.template``)
              describing the multi-Gaussian-plus-background model
              (``n_gauss``, ``n_poly``, ``wmin``, ``wmax``, ``fit``, ...).
            * ``parinfo`` (list[dict]): Per-parameter ``mpfit`` constraint
              dicts (``tmplt.parinfo``), mutated in place with rescaled
              initial guesses for each pixel before each fit.
            * ``min_points`` (int): Minimum number of valid wavelength
              samples required to attempt a fit; pixels with fewer are
              marked as failed without fitting.

    Returns:
        tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray, numpy.ndarray]:
            ``out_params`` -- best-fit parameter vectors, shape
            ``(n_pixels, n_params)`` (zero where the fit was skipped or
            failed).
            ``out_perror`` -- 1-sigma parameter uncertainties from
            ``mpfit``, shape ``(n_pixels, n_params)`` (zero where skipped or
            failed).
            ``out_status`` -- per-pixel ``mpfit``/eispac status codes, shape
            ``(n_pixels,)`` (``-1`` = not enough data; ``<= 0`` generally =
            failure; ``> 0`` = success).
            ``out_chi2`` -- per-pixel reduced chi-squared
            (``fnorm / max(1, dof)``), shape ``(n_pixels,)`` (zero where the
            fit was skipped).
    """
    wave_row, int_row, err_row, template, parinfo, min_points = args
    n_pixels = int_row.shape[0] 
    
    n_params = len(parinfo) 
    n_gauss = template['n_gauss']
    n_poly = template['n_poly']
    min_w = template['wmin']
    max_w = template['wmax']
    oldguess = template['fit']
    
    out_params = np.zeros((n_pixels, n_params))
    out_perror = np.zeros((n_pixels, n_params))
    out_status = np.zeros(n_pixels)
    out_chi2   = np.zeros(n_pixels)

    for i in range(n_pixels):
        wave_i = wave_row[i, :]
        int_i = int_row[i, :]
        err_i = err_row[i, :]

        # Strict check matching eispac: 
        # Only fit if err > 0 AND wavelength is within window
        loc_good = np.where((err_i > 0) & (wave_i >= min_w) & (wave_i <= max_w))[0]
        
        if len(loc_good) < min_points: 
            out_status[i] = -1 # Matches eispac 'not enough data' code
            continue

        w_g = wave_i[loc_good]
        i_g = int_i[loc_good]
        e_g = err_i[loc_good]

        # Update guess
        newguess = scale_guess(w_g, i_g, oldguess, n_gauss, n_poly)
        for k in range(len(newguess)): 
            parinfo[k]['value'] = newguess[k]

        fa = {'x': w_g, 'y': i_g, 'error': e_g, 'n_gauss': n_gauss, 'n_poly': n_poly}
        
        out = mpfit(fit_fns.multigaussian_deviates, parinfo=parinfo,
                    functkw=fa, xtol=1e-6, ftol=1e-6, gtol=1e-6,
                    maxiter=2000, quiet=1)
        
        out_status[i] = out.status
        out_chi2[i] = out.fnorm / max(1, out.dof)
        
        if out.status > 0:
            out_params[i, :] = out.params
            out_perror[i, :] = out.perror

    return out_params, out_perror, out_status, out_chi2


def fit_spectra_joblib(data_cube, tmplt, n_jobs=48, component=0, fill_masked=True):
    """Fit a two-component Gaussian spectral model to every pixel of an EIS
    data cube in parallel (row-by-row, via ``joblib``), convert the raw fit
    parameters of the requested component into physical intensity/velocity/
    line-width maps with propagated uncertainties, zero out pixels where the
    fit failed, and (optionally) inpaint masked spectral samples in the
    returned data cube with the fitted model curve.

    The cube's data/error/wavelength arrays are first copied into clean
    ``float64`` working arrays with masked and "bad" (non-positive
    uncertainty) samples zeroed out -- matching the cleaning ``eispac``
    itself performs before fitting -- and dispatches one
    ``_worker_fit_chunk`` task per detector row to a
    ``joblib.Parallel(backend="loky")`` pool. The fitted Gaussian
    peak/centroid/width of ``component`` are then converted to physical
    units: intensity via the Gaussian-area formula
    ``sqrt(2*pi) * peak * width``, velocity via the Doppler formula
    ``c * (centroid - rest_wavelength) / rest_wavelength`` (with
    ``c = 299792.458`` km/s and ``rest_wavelength`` taken from the
    template's ``parinfo`` entry for the centroid), and their corresponding
    1-sigma uncertainties via standard error propagation (relative errors
    added in quadrature for intensity, direct rescaling for velocity).
    Pixels whose fit ``status`` is non-positive (i.e. the fit did not
    converge / was not attempted) have their intensity, velocity, raw
    width, and propagated intensity/velocity errors forced to zero.

    Args:
        data_cube (eispac_cube or sunraster.Cube): EIS data cube providing
            ``.data`` (raw intensity samples), ``.uncertainty.array``
            (per-sample 1-sigma uncertainties), ``.wavelength`` (per-pixel
            wavelength grid, same shape as ``.data``), and ``.mask``
            (boolean array flagging samples to exclude from the fit, or
            ``None`` if no masking is needed).
        tmplt (eispac_template): EISPAC fit template providing
            ``.template`` (the model dict passed to ``mpfit``/
            ``multigaussian``, including ``n_gauss`` and ``n_poly``) and
            ``.parinfo`` (the list of per-parameter constraint dicts; the
            entry at index ``component*3 + 1`` supplies the rest
            wavelength used for the velocity conversion).
        n_jobs (int): Number of worker processes passed to
            ``joblib.Parallel`` (one detector row per task). Defaults to
            48; should be set to roughly the number of available CPU
            cores.
        component (int): Index of the Gaussian component (0-based) whose
            peak/centroid/width parameters are converted into the returned
            intensity/velocity/width maps. The corresponding parameter
            indices in ``full_params``/``full_perror`` are
            ``component*3``, ``component*3 + 1``, and ``component*3 + 2``.
            Defaults to 0 (the primary component).
        fill_masked (bool): If True and ``data_cube.mask`` is not ``None``,
            reconstruct the full multi-Gaussian model curve
            (``eispac.core.fitting_functions.multigaussian``) for every
            pixel that has at least one masked wavelength sample and whose
            fit converged (``status > 0``), then overwrite just the masked
            samples of ``corrected_data`` with the corresponding model
            values -- i.e. model-based inpainting of bad/missing spectral
            samples. If False (or if the cube has no mask), masked samples
            in ``corrected_data`` remain zeroed as set during the initial
            cleaning step.

    Returns:
        tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray, numpy.ndarray]:
            ``param_map`` -- array of shape ``(3, Ny, Nx)`` stacking the
            physical-unit ``(intensity, velocity, raw_width)`` maps derived
            from ``component``'s fitted parameters (intensity in the data
            cube's native radiance units, velocity in km/s, width in the
            cube's native wavelength units, e.g. Angstrom); pixels with a
            failed fit are set to zero.
            ``error_map`` -- array of shape ``(3, Ny, Nx)`` stacking the
            propagated 1-sigma uncertainties
            ``(err_intensity, err_velocity, err_width)`` corresponding
            elementwise to ``param_map``; pixels with a failed fit have
            ``err_intensity``/``err_velocity`` set to zero (``err_width``
            is left as the raw propagated fit error).
            ``full_status`` -- integer array of shape ``(Ny, Nx)`` with the
            ``mpfit`` convergence status code for every pixel (positive
            values indicate a converged fit; non-positive values indicate
            the fit failed or was skipped).
            ``corrected_data`` -- array of shape matching ``data_cube.data``
            holding the cleaned (masked/bad samples zeroed) spectral data
            cube, with masked samples optionally replaced by model-curve
            values when ``fill_masked`` is True (see above).
    """
    print(f" + Computing fit for component {component} on {n_jobs} cores...")
    
    # 1. Prepare Data & Explicit Cleaning
    # -------------------------------------------------------
    # We copy input data to safe arrays. 
    # These 'safe' arrays will eventually become the 'corrected' data.
    safe_data = np.array(data_cube.data).astype(np.float64)
    safe_errs = np.array(data_cube.uncertainty.array).astype(np.float64)
    safe_wave = np.array(data_cube.wavelength).astype(np.float64)

    # Apply Mask (Set bad data to 0 for the fitter)
    if data_cube.mask is not None and np.any(data_cube.mask):
        loc_masked = np.where(data_cube.mask == True)
        safe_data[loc_masked] = 0
        safe_errs[loc_masked] = 0
            
    # Handle "Bad Data" (negative errors) matching eispac logic
    loc_bad = np.where(safe_errs <= 0)
    safe_data[loc_bad] = 0
    safe_errs[loc_bad] = 0
    # -------------------------------------------------------

    n_rows = safe_data.shape[0]
    p_base = tmplt.parinfo
    t_base = tmplt.template
    
    # 2. Run Parallel Fit (Standard)
    # -------------------------------------------------------
    tasks = []
    for y in range(n_rows):
        tasks.append((
            safe_wave[y, :, :], 
            safe_data[y, :, :], 
            safe_errs[y, :, :], 
            t_base, 
            copy.deepcopy(p_base), 
            7 # min_points
        ))

    results = Parallel(n_jobs=n_jobs, backend="loky", verbose=5)(
        delayed(_worker_fit_chunk)(t) for t in tasks
    )
    
    full_params = np.stack([r[0] for r in results])
    full_perror = np.stack([r[1] for r in results]) 
    full_status = np.stack([r[2] for r in results])

    # 3. Parameter Extraction (Same as before)
    # -------------------------------------------------------
    idx_peak = component * 3
    idx_cent = component * 3 + 1
    idx_width = component * 3 + 2

    raw_peak = full_params[:, :, idx_peak]
    raw_cent = full_params[:, :, idx_cent]
    raw_width = full_params[:, :, idx_width]
    err_peak = full_perror[:, :, idx_peak]
    err_cent = full_perror[:, :, idx_cent]
    err_width = full_perror[:, :, idx_width]

    intensity = np.sqrt(2 * np.pi) * raw_peak * raw_width
    
    with np.errstate(divide='ignore', invalid='ignore'):
        err_intensity = intensity * np.sqrt((err_peak/raw_peak)**2 + (err_width/raw_width)**2)
    err_intensity = np.nan_to_num(err_intensity)

    rest_wave = p_base[idx_cent]['value'] 
    # Calculate absolute velocity to ensure 1-to-1 matching with datacube spectra
    velocity = 299792.458 * (raw_cent - rest_wave) / rest_wave
    err_velocity = 299792.458 * (err_cent / rest_wave)

    # Filter bad fits
    bad_mask = (full_status <= 0)
    intensity[bad_mask] = 0
    velocity[bad_mask] = 0
    raw_width[bad_mask] = 0
    err_intensity[bad_mask] = 0
    err_velocity[bad_mask] = 0

    param_map = np.stack((intensity, velocity, raw_width))
    error_map = np.stack((err_intensity, err_velocity, err_width))

    # 4. Inpainting / Correction Logic
    # -------------------------------------------------------
    corrected_data = safe_data # This is our output array (masked values are currently 0)
    
    if fill_masked and data_cube.mask is not None:
        print(" + Inpainting masked pixels with fitted model values...")
        
        # We need the model function to reconstruct the spectrum
        # eispac.core.fitting_functions.multigaussian(x, params, n_gauss, n_poly)
        n_gauss = t_base['n_gauss']
        n_poly = t_base['n_poly']
        
        # Find pixels (y, x) that have at least one masked wavelength point
        # This optimization prevents iterating over millions of clean pixels
        mask_3d = data_cube.mask
        bad_y, bad_x = np.where(np.any(mask_3d, axis=2))
        unique_bad_pixels = list(set(zip(bad_y, bad_x)))

        for y, x in unique_bad_pixels:
            # We can ONLY inpaint if the fit actually worked!
            if full_status[y, x] > 0:
                # 1. Get the wavelengths for this pixel
                w_pixel = safe_wave[y, x, :]
                
                # 2. Get the fitted parameters for this pixel
                p_pixel = full_params[y, x, :]
                
                # 3. Calculate the full model curve
                # CORRECTION: p_pixel (params) comes FIRST, w_pixel (x) comes SECOND
                model_spectrum = fit_fns.multigaussian(p_pixel, w_pixel, n_gauss, n_poly)
                
                # 4. Identify which specific points were masked
                pixel_mask = mask_3d[y, x, :]
                
                # 5. Overwrite ONLY the masked points with the model values
                corrected_data[y, x, pixel_mask] = model_spectrum[pixel_mask]

    return param_map, error_map, full_status, corrected_data


def eis_to_ssi_interpolator(data_cube, cube_wavelength=None, lamdim=21, kind='cubic', pad_mode='edge'):
    """Resample an EIS spectral data cube from its native (per-pixel,
    generally non-uniform) wavelength grid onto the uniform SSI detector
    wavelength grid via 1D interpolation, pixel by pixel.

    The target grid is built around the rest wavelength ``WAVELENGTH``
    using ``DISPERSION_SCALE`` (converted from m/Angstrom-per-pixel
    convention to Angstrom via division by 1000) as the per-pixel spacing,
    centered so index ``lamdim // 2`` falls on ``WAVELENGTH``:
    ``WAVELENGTH + DISPERSION_SCALE/1000 * (arange(lamdim) - lamdim//2)``.
    For every spatial pixel ``(iy, ix)``, the function discards
    non-finite wavelength/flux samples, requires at least 2 valid samples
    to interpolate (otherwise the output spectrum for that pixel is filled
    with NaN), and fits a ``scipy.interpolate.interp1d`` of kind ``kind``
    over the valid samples. Out-of-range evaluation is handled according to
    ``pad_mode``: ``'edge'`` clamps to the first/last valid flux values,
    any other value fills out-of-range points with 0. Interpolation
    failures for a given pixel (e.g. a non-monotonic source grid raising
    inside ``interp1d``) also result in that pixel's spectrum being filled
    with NaN.

    Args:
        data_cube (eispac_cube or numpy.ndarray): Either an ``EISCube``
            instance, in which case its ``.wavelength`` and ``.data``
            attributes are used as the source wavelength grid and flux
            data (and any explicitly passed ``cube_wavelength`` is
            ignored), or a raw ``numpy.ndarray`` of flux data of shape
            ``(Ny, Nx, L_src)``, in which case ``cube_wavelength`` must be
            supplied separately.
        cube_wavelength (numpy.ndarray, optional): Source per-pixel
            wavelength grid of shape ``(Ny, Nx, L_src)``, required when
            ``data_cube`` is a plain array rather than an ``EISCube``
            (ignored otherwise). Defaults to ``None``.
        lamdim (int): Number of pixels in the wavelength dimension of the
            output SSI grid (i.e. the length of ``wavelength_grid_target``
            and the trailing dimension of the returned array). Defaults to
            21.
        kind (str): Interpolation kind passed through to
            ``scipy.interpolate.interp1d`` (e.g. ``'linear'``,
            ``'cubic'``). Defaults to ``'cubic'``.
        pad_mode (str): Strategy for filling target-grid points that fall
            outside the valid source wavelength range for a given pixel.
            ``'edge'`` clamps to the nearest valid edge flux value; any
            other value fills with 0 (passed as ``interp1d``'s
            ``fill_value``). Defaults to ``'edge'``.

    Returns:
        numpy.ndarray: ``data_cube_interpolated``, an array of shape
        ``(Ny, Nx, lamdim)`` and the same dtype as the source flux data,
        holding the per-pixel spectra resampled onto
        ``wavelength_grid_target``. Pixels with fewer than 2 valid source
        samples, or for which interpolation raised an exception, are
        filled entirely with NaN.
    """
    if isinstance(data_cube, EISCube):
        cube_wavelength = data_cube.wavelength
        cube_data = data_cube.data
    else:
        cube_data = data_cube

    wavelength_grid_target = (
        WAVELENGTH + 
        DISPERSION_SCALE/1000 * (np.arange(lamdim)-lamdim//2)
    )

    wavelength_grid_source = cube_wavelength

    # Prepare output array with new wavelength dimension
    y_sz, x_sz, _ = cube_data.shape
    lamdim = wavelength_grid_target.shape[0]
    data_cube_interpolated = np.zeros((y_sz, x_sz, lamdim), dtype=cube_data.dtype)

    for iy in range(y_sz):
        for ix in range(x_sz):
            wl_src = wavelength_grid_source[iy, ix, :]
            flux_src = cube_data[iy, ix, :]

            # Check for monotonicity & valid values
            valid = np.isfinite(wl_src) & np.isfinite(flux_src)
            if valid.sum() < 2:
                data_cube_interpolated[iy, ix, :] = np.nan
                continue

            try:
                if pad_mode == 'edge':
                    edge_vals = (flux_src[valid][0], flux_src[valid][-1])
                else:
                    edge_vals = 0
                interp_fn = interp1d(wl_src[valid], flux_src[valid], kind=kind,
                                        bounds_error=False, fill_value=edge_vals)
                data_cube_interpolated[iy, ix, :] = interp_fn(wavelength_grid_target)
            except Exception as e:
                data_cube_interpolated[iy, ix, :] = np.nan
    
    return data_cube_interpolated


def eis_random_cropper2(param3d, data_cube, mask, numcopies=5, patchsize=(64,64)):
    """Sample a pool of candidate patch locations that entirely avoid
    masked (bad) pixels, then return the ``numcopies`` highest-intensity
    patches cropped from ``param3d`` and ``data_cube`` at those locations.

    Valid top-left patch coordinates -- those for which the
    ``patchsize``-sized window contains zero masked pixels -- are found in
    O(H*W) via an Integral Image / Summed-Area-Table built by cumulatively
    summing ``mask`` (padded with a leading zero row/column): the mask sum
    over any candidate window is then obtained in O(1) via the standard
    inclusion-exclusion combination of four integral-image lookups, and
    windows whose sum is exactly 0 are kept as valid candidates. A random
    subset of up to ``min(32, 3 * numcopies)`` valid coordinates is drawn
    (or all of them, if fewer are available), each is cropped from both
    ``param3d`` and ``data_cube`` and scored by the summed intensity
    (channel 0) within the patch, and the ``numcopies`` candidates with the
    highest score are returned, sorted in descending order of score.

    Args:
        param3d (numpy.ndarray): Per-pixel physical parameter map of shape
            ``(3, H, W)`` -- channels ``(intensity, velocity, width)`` --
            from which patches are cropped and against which patches are
            scored (channel 0, intensity).
        data_cube (numpy.ndarray): Spectral data cube of shape
            ``(H, W, L)`` aligned spatially with ``param3d``, from which
            corresponding spectral patches are cropped.
        mask (numpy.ndarray): Binary validity mask of shape ``(H, W)``
            aligned with ``param3d``/``data_cube``, where 1 marks a bad
            (excluded) pixel and 0 marks a good pixel. A candidate patch
            is valid only if its window contains no bad pixels.
        numcopies (int): Number of top-scoring patches to return. Defaults
            to 5.
        patchsize (tuple[int, int]): ``(height, width)`` of the square (or
            rectangular) crop window, in pixels. Defaults to ``(64, 64)``.

    Returns:
        tuple[list[numpy.ndarray], list[numpy.ndarray], list[tuple[int, int]]]:
            ``param3d_cropped`` -- list of ``numcopies`` (or fewer, if not
            enough valid locations exist) parameter-map patches, each of
            shape ``(3, pH, pW)``, copied from ``param3d`` and sorted by
            descending intensity score.
            ``data_cube_cropped`` -- list of corresponding spectral-cube
            patches, each of shape ``(pH, pW, L)``, copied from
            ``data_cube`` in the same order as ``param3d_cropped``.
            ``patch_coords`` -- list of ``(y, x)`` top-left pixel
            coordinates (in the original, uncropped image) for each
            returned patch, in the same order as the other two lists.

    Raises:
        AssertionError: If ``param3d``'s spatial shape does not match
            ``data_cube``'s leading two dimensions, or if ``mask``'s shape
            does not match ``param3d``'s spatial shape.
        ValueError: If ``patchsize`` is larger than the image in either
            dimension (no valid top-left position exists), or if the mask
            is dense enough that no ``patchsize``-sized window is entirely
            unmasked.
    """
    # 0. Shape Validations
    assert param3d.shape[1:] == data_cube.shape[:2], "Param and Data shapes don't match!"
    assert mask.shape == param3d.shape[1:], "Mask shape does not match H, W!"

    H, W = param3d.shape[1:]
    pH, pW = patchsize
    
    # The last valid top-left index
    max_y = H - pH
    max_x = W - pW

    if max_y < 0 or max_x < 0:
        raise ValueError(f"Image ({H},{W}) smaller than patch {patchsize}")

    # 1. Compute 'Validity Map' using Integral Image
    # We want to know the sum of mask pixels for every possible patch window.
    # Integral image allows calculating sum of any rect in O(1).
    
    # Pad mask with one row/col of zeros for easy indexing (A, B, C, D trick)
    # integral_img[y, x] = sum of all pixels above-left of (y,x)
    pad_mask = np.pad(mask, ((1, 0), (1, 0)), mode='constant', constant_values=0)
    integral_img = pad_mask.cumsum(axis=0).cumsum(axis=1)

    # We want the sum inside the box for top-left (y,x).
    # The box corners in the integral image are:
    # Top-Left: (y, x)      Bottom-Right: (y+pH, x+pW)
    # Note: Because of padding, integral_img index [y] corresponds to image coord [y-1].
    # So image coord 0 is integral index 1. 
    # The sum of box [y:y+pH, x:x+pW] is:
    # I[y+pH, x+pW] - I[y, x+pW] - I[y+pH, x] + I[y, x]
    
    # We define ranges for the "Top-Left" of the patches we want to check
    # We check all y from 0 to max_y, and x from 0 to max_x
    
    # Vectorized calculation for all valid top-left positions:
    # S[y,x] is the sum of mask pixels for a patch starting at y,x
    patch_sums = (integral_img[pH : max_y + pH + 1, pW : max_x + pW + 1] 
                  - integral_img[0 : max_y + 1,      pW : max_x + pW + 1] 
                  - integral_img[pH : max_y + pH + 1, 0 : max_x + 1] 
                  + integral_img[0 : max_y + 1,      0 : max_x + 1])

    # 2. Find Valid Coordinates (where sum is 0)
    valid_y, valid_x = np.nonzero(patch_sums == 0)
    
    num_valid = len(valid_y)
    if num_valid == 0:
        raise ValueError("Mask is too dense; no valid patch locations found.")

    # 3. Sample from Valid Coordinates
    pool_size = min(32, 3 * numcopies)
    
    if num_valid <= pool_size:
        # If valid spots are scarce, take them all
        chosen_indices = np.arange(num_valid)
    else:
        # Randomly sample indices without replacement
        chosen_indices = np.random.choice(num_valid, size=pool_size, replace=False)

    candidates = []

    for idx in chosen_indices:
        y = valid_y[idx]
        x = valid_x[idx]

        # Extract views
        p_patch = param3d[:, y:y+pH, x:x+pW]
        d_patch = data_cube[y:y+pH, x:x+pW]

        score = np.sum(p_patch[0]) # Score by intensity

        candidates.append({
            'score': score,
            'p_patch': p_patch.copy(),
            'd_patch': d_patch.copy(),
            'patch_coords': (y, x)
        })

    # 4. Sort and Return
    candidates.sort(key=lambda item: item['score'], reverse=True)
    top_candidates = candidates[:numcopies]

    param3d_cropped = [c['p_patch'] for c in top_candidates]
    data_cube_cropped = [c['d_patch'] for c in top_candidates]
    patch_coords = [c['patch_coords'] for c in top_candidates]

    return param3d_cropped, data_cube_cropped, patch_coords

def quickplot(path=None, array=None, patch_coords=None, patchsize=(64,64), title=None):
    """Quickly visualize a saved or in-memory ``(intensity, velocity,
    width)`` parameter map using ``Source.plot``, optionally overlaying
    rectangles marking candidate crop-patch locations.

    Exactly one of ``path`` or ``array`` should be supplied to provide the
    data. When loading from ``path``, the file is expected to be a
    ``numpy`` ``.npy``/``.npz`` archive (``allow_pickle=True``) whose
    loaded object is a dict-like with ``'int'``, ``'vel'``, and ``'width'``
    keys. The three channels are stacked into a ``param3d`` array and
    wrapped in a ``Source`` (with ``pix=False``, i.e. physical/display
    units) for plotting via its ``.plot`` method. If ``patch_coords`` is
    given, a blue unfilled rectangle of size ``patchsize`` is drawn on the
    first axis (``ax[0]``, the intensity panel) at each ``(y, x)``
    top-left coordinate, and each coordinate is also printed as
    ``(x, y)``. The figure is displayed interactively via ``plt.show()``.

    Args:
        path (str, optional): Path to a ``.npy``/``.npz`` file containing a
            dict-like object with ``'int'``, ``'vel'``, ``'width'`` arrays.
            If provided, takes precedence in determining the data source
            (checked before ``array``) and also supplies the default plot
            title (its last 20 characters) when ``title`` is not given.
            Defaults to ``None``.
        array (numpy.ndarray, optional): Pre-stacked parameter array of
            shape ``(3, H, W)`` with channels ``(intensity, velocity,
            width)``, used as the data source when ``path`` is ``None``.
            Defaults to ``None``.
        patch_coords (list[tuple[int, int]], optional): List of ``(y, x)``
            top-left pixel coordinates at which to draw
            ``patchsize``-sized rectangle overlays on the intensity panel.
            If ``None``, no overlays are drawn. Defaults to ``None``.
        patchsize (tuple[int, int]): ``(height, width)`` of the overlay
            rectangles, in pixels, matching the convention of
            ``eis_random_cropper2``. Defaults to ``(64, 64)``.
        title (str, optional): Plot title to use when ``path`` is ``None``
            (ignored, and overridden by the last 20 characters of ``path``,
            when ``path`` is provided). Defaults to ``None``.

    Returns:
        tuple[matplotlib.figure.Figure, numpy.ndarray]: ``(fig, ax)``, the
        figure and array of axes returned by ``Source.plot``, after the
        figure has been displayed via ``plt.show()``.
    """
    p1,p2=patchsize
    if path is not None:
        data = np.load(path, allow_pickle=True).item()
    elif array is not None:
        data = {
            'int': array[0],
            'vel': array[1],
            'width': array[2]
        }
    sr = Source(param3d=np.stack([data['int'], data['vel'], data['width']]), pix=False)
    tit = path[-20:] if path is not None else title
    fig, ax = sr.plot(title=tit)
    if patch_coords is not None:
        for y, x in patch_coords:
            print(f'({x},{y})')
            ax[0].add_patch(plt.Rectangle((x, y), p2, p1, fill=False, edgecolor='blue', linewidth=2))
    plt.show()
    return fig, ax


def download_eis(date_str, local_dir):
    """Download the L2 data and header HDF5 files for a single Hinode/EIS
    raster from the public MSSL mirror, skipping any files that already
    exist locally.

    Builds the remote URL from ``date_str`` as
    ``https://vsolar.mssl.ucl.ac.uk/eispac/hdf5/{year}/{month}/{day}/`` and
    downloads ``eis_{date_str}.data.h5`` and ``eis_{date_str}.head.h5``
    into ``local_dir`` (created if missing). Uses ``curl -L -o`` if
    available on ``PATH``, falling back to ``wget -O`` otherwise. Files
    that already exist at the destination path are skipped without
    re-downloading. If a download subprocess exits with a non-zero status,
    an error is printed and any partially-written file at the destination
    is removed.

    Args:
        date_str (str): Raster date/time identifier in ``'YYYYMMDD...'``
            form (e.g. ``'20120216_001022'`` or just ``'20120216'``); only
            the first 8 characters are used to build the remote directory
            path (``year = date_str[0:4]``, ``month = date_str[4:6]``,
            ``day = date_str[6:8]``), while the full string is used
            verbatim in the downloaded filenames
            (``eis_{date_str}.data.h5`` / ``eis_{date_str}.head.h5``).
        local_dir (str): Local directory into which the downloaded files
            are saved; created (including parents) if it does not already
            exist.

    Returns:
        None: This function performs downloads for their side effects
        (writing files to ``local_dir``) and prints progress/status
        messages; it does not return a value.
    """
    # 1. Setup paths
    os.makedirs(local_dir, exist_ok=True)
    
    # Parse date: '20120216' -> '2012', '02', '16'
    year, month, day = date_str[0:4], date_str[4:6], date_str[6:8]
    
    # NEW URL: MSSL Mirror
    base_url = f"https://vsolar.mssl.ucl.ac.uk/eispac/hdf5/{year}/{month}/{day}/"
    
    filenames = [f"eis_{date_str}.data.h5", f"eis_{date_str}.head.h5"]
    
    # Check for curl (preferred) or wget
    has_curl = shutil.which("curl") is not None

    for fname in filenames:
        local_path = os.path.join(local_dir, fname)
        remote_url = base_url + fname

        if os.path.exists(local_path):
            print(f"File exists, skipping: {fname}")
            continue

        print(f"Downloading {fname} from MSSL...")
        
        if has_curl:
            # -L follows redirects, -o writes to file
            cmd = ["curl", "-L", "-o", local_path, remote_url]
        else:
            # -O (uppercase) writes to file in wget
            cmd = ["wget", "-O", local_path, remote_url]

        try:
            subprocess.run(cmd, check=True)
            print(f"Success: {fname}")
        except subprocess.CalledProcessError:
            print(f"FAILED to download {fname}.")
            # Clean up empty/failed file
            if os.path.exists(local_path):
                os.remove(local_path)