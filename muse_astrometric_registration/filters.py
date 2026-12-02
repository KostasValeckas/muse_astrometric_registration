"""Module for filtering and processing images."""

from muse_astrometric_registration.stats import longest_run
from scipy.ndimage import gaussian_filter, map_coordinates
from numpy.fft import fft2, fftshift
from scipy.signal.windows import tukey
from scipy.interpolate import griddata

import numpy as np


def remove_nans(image, fill_value=0, logger=None):
    """
    Wrapper function to np.nan_to_num to replace NaN values in the image with zeros.
    """

    if logger:
        logger.info(f"Replacing NaN values in the image with fill_value: {fill_value}")

    return np.nan_to_num(image, nan=fill_value)


def interpolate_nans(image, logger=None):
    """
    Interpolate NaN values in a 2D image using cubic interpolation.

    Falls back to nearest-neighbor interpolation for NaN pixels
    that cubic interpolation cannot fill, such as pixels outside
    the convex hull of valid points.
    """
    if logger:
        logger.info("Interpolating NaN values in the image using cubic interpolation.")

    image = np.asarray(image, dtype=float)
    nan_mask = np.isnan(image)

    # Return a copy if there are no NaNs
    if not np.any(nan_mask):
        return image.copy()

    # Coordinates of valid and missing pixels
    valid_coords = np.array(np.where(~nan_mask)).T
    nan_coords = np.array(np.where(nan_mask)).T

    # Values at valid pixels
    valid_values = image[~nan_mask]

    # Ensure there are enough valid points for interpolation
    if len(valid_values) < 4:
        if logger:
            logger.warning(
                "Too few valid pixels for cubic interpolation; "
                "using nearest-neighbor interpolation."
            )
        interpolated_values = griddata(
            valid_coords, valid_values, nan_coords, method="nearest"
        )
    else:
        # Cubic interpolation
        interpolated_values = griddata(
            valid_coords, valid_values, nan_coords, method="cubic"
        )

        # Fill any remaining NaNs using nearest-neighbor interpolation
        missing = np.isnan(interpolated_values)
        if np.any(missing):
            interpolated_values[missing] = griddata(
                valid_coords,
                valid_values,
                nan_coords[missing],
                method="nearest",
            )

    # Fill missing pixels without modifying the original image
    interpolated_image = image.copy()
    interpolated_image[nan_mask] = interpolated_values

    return interpolated_image


# default threshold of `bright_source_threshold`, in robust standard deviations
# above the median of the frame. On the MUSE frames of NGC1365 the old absolute
# threshold of the bright source mask (500, in MUSE units) was 7 - 118 robust
# sigmas above the median, ~55 on most frames.
BRIGHT_SOURCE_SIGMA = 50.0


def bright_source_threshold(image, threshold_sigma=BRIGHT_SOURCE_SIGMA):
    """
    Detection threshold of the bright star filter (`find_bright_stars`),
    relative to the frame:
    median + `threshold_sigma` * MAD standard deviation of its finite, non-zero
    pixels (zeros are filled NaNs or masked pixels). Scales with the frame, so
    it does not depend on the unit of the image.

    Returns
    -------
    float
        The threshold, or inf (nothing removed) if the frame has no valid
        pixels or no scatter.
    """

    from astropy.stats import mad_std

    values = np.asarray(image, dtype=float)
    values = values[np.isfinite(values) & (values != 0)]

    if values.size == 0:
        return np.inf

    scatter = mad_std(values)

    if not np.isfinite(scatter) or scatter <= 0:
        return np.inf

    return float(np.median(values) + threshold_sigma * scatter)


def mask_zero_as_bpm(image, logger=None):
    """
    Create a bad pixel mask (BPM) for the image where pixels with a value of zero are considered bad.
    """

    if logger:
        logger.info("Creating a bad pixel mask (BPM) for pixels with value zero.")

    # Create a BPM where pixels with value zero are marked as True (bad)
    bpm = image == 0

    masked_image = np.ma.masked_array(image, mask=bpm)

    return masked_image, bpm


def _shrink(finite, window, min_run, logger=None):
    """
    Shrink window = [top, bottom, left, right] (trims from each side) until
    every edge passes. min_run=None requires the whole edge to be finite.
    """
    nrows, ncols = finite.shape
    top, bottom, left, right = window

    def ok(edge):
        """True if the edge is usable: no NaN at all (`min_run` None), or a long enough finite run."""
        if min_run is None:
            return edge.all()
        return longest_run(edge) >= min(min_run, edge.size)

    changed = True
    while changed:
        changed = False
        r0, r1 = top, nrows - bottom
        c0, c1 = left, ncols - right
        if r1 - r0 < 1 or c1 - c0 < 1:
            if logger:
                logger.warning(
                    "Window collapsed; no valid region found. Returning original window."
                )
            return window

        if not ok(finite[r0, c0:c1]):
            top += 1
            changed = True
        if not ok(finite[r1 - 1, c0:c1]):
            bottom += 1
            changed = True
        if not ok(finite[r0:r1, c0]):
            left += 1
            changed = True
        if not ok(finite[r0:r1, c1 - 1]):
            right += 1
            changed = True

    return [top, bottom, left, right]


def estimate_nan_window(image, min_run=100, logger=None):
    """
    Find the window of the image whose edges are free of NaNs.

    The edges are shrunk in two passes: first until every edge has at least
    `min_run` consecutive finite pixels, then until no edge contains a NaN.

    Parameters
    ----------
    image : 2D array
        Image with non-finite borders.
    min_run : int
        Minimum number of consecutive finite pixels per edge in the first pass.
    logger : logging.Logger, optional
        Logger for the progress messages.

    Returns
    -------
    (top, bottom, left, right), (height, width)
        Number of rows / columns cut from each side, and the size of the window.
    """

    if logger:
        logger.info(
            f"Estimating window of finite pixels with minimum finite array size: {min_run}"
        )

    finite = np.isfinite(image)
    nrows, ncols = image.shape

    # Pass 1: each edge needs >= min_run consecutive finite pixels
    w1 = _shrink(finite, [0, 0, 0, 0], min_run, logger=logger)
    if logger:
        logger.info(
            "Pass 1 (run criterion): top=%d, bottom=%d, left=%d, right=%d" % tuple(w1)
        )

    # Pass 2: continue from pass-1 window, each edge must contain no NaN at all
    w2 = _shrink(finite, w1, None, logger=logger)
    if logger:
        logger.info(
            "Pass 2 (no NaN on edges): top=%d, bottom=%d, left=%d, right=%d" % tuple(w2)
        )

    top, bottom, left, right = w2
    height = nrows - top - bottom
    width = ncols - left - right
    if logger:
        logger.info(f"Final window: height={height}, width={width}")

    return (top, bottom, left, right), (height, width)


def dog_passband(sigma, ratio=1.6, level=0.2):
    """Frequency range (cycles/pixel) where the DoG response >= level * peak."""
    f = np.linspace(1e-4, 0.5, 4000)
    h = np.exp(-2 * (np.pi * sigma * f) ** 2) - np.exp(
        -2 * (np.pi * ratio * sigma * f) ** 2
    )
    keep = f[h >= level * h.max()]
    return keep[0], keep[-1]


def dog(img, sigma, ratio=1.6):
    """DoG with a fixed sigma *ratio*: sigma sets the band centre, ratio the
    (fractional) bandwidth.  Absolute sigma differences only scale amplitude."""
    return gaussian_filter(img, sigma, mode="nearest") - gaussian_filter(
        img, ratio * sigma, mode="nearest"
    )


# --------------------------------------------------------------------------
# spectrum -> rings -> angular correlation
# --------------------------------------------------------------------------
def polar_rings(img, f_lo, f_hi, n_theta, pad=2):
    """Whitened rings of sqrt(power spectrum) on a linear (|f|, theta) grid.

    * theta covers [0, 180 deg) only (power spectrum is point-symmetric),
      so the angular axis is exactly periodic with period 180 deg.
    * 2x zero padding makes |F|^2 (FT of the autocorrelation) essentially
      band-limited, so cubic interpolation of it is accurate.
    * Each ring is mean-subtracted and unit-variance so that the steep radial
      power-law of the spectrum cannot dominate the correlation.
    """
    ny, nx = img.shape
    P = pad * max(ny, nx)
    pw = np.abs(fftshift(fft2(img, s=(P, P)))) ** 2
    c = P // 2  # DC bin after fftshift
    n_r = max(8, int(round((f_hi - f_lo) * P)))
    f = np.linspace(f_lo, f_hi, n_r)
    theta = np.arange(n_theta) * (np.pi / n_theta)
    rr = (f * P)[:, None]
    rows = c + rr * np.sin(theta)[None, :]
    cols = c + rr * np.cos(theta)[None, :]
    ring = map_coordinates(pw, [rows, cols], order=3, mode="nearest")
    ring = np.sqrt(np.clip(ring, 0, None))
    ring -= ring.mean(axis=1, keepdims=True)
    sd = ring.std(axis=1, keepdims=True)
    ring /= np.where(sd > 0, sd, 1.0)
    return ring, f


def radial_window(shape, taper=0.4):
    """Rotation-invariant (disk) Tukey window, centred on (N-1)/2 like
    scipy.ndimage.rotate.  Unlike a separable Hann it has no frame-fixed
    cross in its spectrum, and a disk inscribed in the frame never sees the
    NaN/empty corners that rotation creates."""
    ny, nx = shape
    y, x = np.indices(shape)
    r = np.hypot(y - (ny - 1) / 2, x - (nx - 1) / 2)
    r_out = min(ny, nx) / 2
    r_in = r_out * (1 - taper)
    w = np.ones(shape)
    ramp = (r > r_in) & (r < r_out)
    w[ramp] = 0.5 * (1 + np.cos(np.pi * (r[ramp] - r_in) / (r_out - r_in)))
    w[r >= r_out] = 0.0
    return w


def tukey2d(shape, taper=0.25):
    """2D Tukey (tapered cosine) window of `shape`, the outer product of two 1D windows."""
    return np.outer(tukey(shape[0], taper), tukey(shape[1], taper))




# --------------------------------------------------------------------------
# Bright star removal (fit and smooth down to the background)
# --------------------------------------------------------------------------
# Defaults of `remove_bright_stars_pair` / `remove_bright_stars`. Sizes are in
# pixels of the frames as they are aligned (the MUSE grid of the pointing,
# 0.2 arcsec per pixel).

# detection threshold, in robust sigmas above the median of the frame (see
# `bright_source_threshold`)
BRIGHT_STAR_SIGMA = BRIGHT_SOURCE_SIGMA
# a source is star-like if its fitted FWHM (major axis) is at most
# BRIGHT_STAR_MAX_FWHM (2 arcsec), its axis ratio (minor / major) at least
# BRIGHT_STAR_MIN_AXIS_RATIO, and its fit residual (sum |data - model| / sum of
# the source model, inside 3 FWHM) at most BRIGHT_STAR_MAX_RESIDUAL. Galaxy
# nuclei and HII regions are kept. The FWHM of a saturated source is not
# constrained (its core is not fitted), so for those the decision rests on the
# axis ratio and the residual.
BRIGHT_STAR_MAX_FWHM = 10.0
BRIGHT_STAR_MIN_AXIS_RATIO = 0.6
BRIGHT_STAR_MAX_RESIDUAL = 0.5
# ... and a Moffat power above this: a galaxy nucleus fitted out to where it
# dominates looks like a core with very heavy wings (its bulge) and ends at
# the lower bound of the fit (BRIGHT_STAR_MIN_BETA); stars had 1.7 - 3.4 on
# the tested frames
BRIGHT_STAR_MIN_STAR_BETA = 1.6
# a star is replaced out to the radius where its fitted profile falls to this
# many noise sigmas of the frame, at most BRIGHT_STAR_MAX_RADIUS
BRIGHT_STAR_LEVEL = 1.0
BRIGHT_STAR_MAX_RADIUS = 60.0
# half-size of the cutout the profile is fitted on
BRIGHT_STAR_FIT_HALFSIZE = 45
# a star found in one frame of a pair is looked for within this distance in
# the other frame (the frames of an alignment are offset by a few pixels)
BRIGHT_STAR_MATCH_RADIUS = 15.0
# Moffat power: lower bound of the fit. beta -> 1 has wings so heavy that
# the removal radius diverges.
BRIGHT_STAR_MIN_BETA = 1.5


def moffat_2d(params, x, y):
    """
    Elliptical Moffat profile on a tilted plane, for the bright star filter.

    params = (b0, bx, by, amplitude, x0, y0, alpha_1, alpha_2, theta, beta):

        b0 + bx (x - x0) + by (y - y0)
        + amplitude * (1 + (u / alpha_1)^2 + (v / alpha_2)^2)^(-beta)

    with (u, v) the coordinates relative to (x0, y0) rotated by theta (radians).
    """
    b0, bx, by, amplitude, x0, y0, alpha_1, alpha_2, theta, beta = params
    dx, dy = x - x0, y - y0
    cos_t, sin_t = np.cos(theta), np.sin(theta)
    u = dx * cos_t + dy * sin_t
    v = -dx * sin_t + dy * cos_t
    return (
        b0
        + bx * dx
        + by * dy
        + amplitude * (1.0 + (u / alpha_1) ** 2 + (v / alpha_2) ** 2) ** (-beta)
    )


def moffat_fwhm(alpha, beta):
    """FWHM of a Moffat profile with core width `alpha` and power `beta`."""
    return 2.0 * alpha * np.sqrt(2.0 ** (1.0 / beta) - 1.0)


def moffat_radius(amplitude, alpha, beta, level):
    """Radius where amplitude * (1 + r^2 / alpha^2)^(-beta) falls to `level`."""
    if not (amplitude > level > 0):
        return 0.0
    return float(alpha * np.sqrt((amplitude / level) ** (1.0 / beta) - 1.0))


def small_scale_noise(image, sigma=3.0):
    """
    Robust standard deviation (MAD) of the small-scale fluctuations of
    `image`: the image minus its gaussian smoothed copy (`sigma` pixels), over
    the finite pixels away from NaNs. This is the noise plus the small-scale
    texture of the frame, what the band-pass filters of FFT and OpticalFlow
    see. It sets the radius out to which a bright star is removed.
    """
    from astropy.stats import mad_std
    from scipy.ndimage import binary_erosion

    finite = np.isfinite(image)
    if not np.any(finite):
        return np.nan

    filled = np.where(finite, image, np.nanmedian(image))
    highpass = filled - gaussian_filter(filled, sigma)
    good = binary_erosion(finite, iterations=int(np.ceil(3 * sigma)))
    values = highpass[good] if np.any(good) else highpass[finite]
    return float(mad_std(values))


def _fit_bright_star(image, peak_xy, excluded, noise, halfsize):
    """
    Fit `moffat_2d` to the source at the pixel `peak_xy` (x, y) of `image`,
    in a cutout of +/- `halfsize` pixels, using the pixels out to where a
    first guess of the profile falls to 5 noise sigmas (at least 6 px).

    A saturated source (a flat top: at least 3 pixels within 2 % of the peak
    height) is fitted without the flat top (grown by 2 pixels, for the
    interpolation of the reprojection), and its amplitude is at least the
    height of the flat top, so the profile is set by the shoulders and the
    wings. Pixels in `excluded` (boolean mask, the other bright sources) and
    NaNs are left out. Residuals are weighted with the noise in the wings and
    10 % of the source in the bright part, with a soft L1 loss (other sources,
    galaxy structure).

    Returns
    -------
    dict or None
        ``params`` (see `moffat_2d`), ``x``, ``y``, ``amplitude``,
        ``alpha_major``, ``beta``, ``fwhm`` (major axis), ``axis_ratio``,
        ``residual`` (sum |data - model| / sum of the source model, inside
        3 FWHM, at least 5 pixels), ``saturated``, ``peak`` (pixel value),
        ``core`` (the pixels left out as saturated, full-frame mask); None if
        the cutout has too few pixels or the fit fails.
    """
    from scipy.optimize import least_squares
    from scipy.ndimage import binary_dilation

    ny, nx = image.shape
    px, py = peak_xy
    x_lo, x_hi = max(px - halfsize, 0), min(px + halfsize + 1, nx)
    y_lo, y_hi = max(py - halfsize, 0), min(py + halfsize + 1, ny)

    data = image[y_lo:y_hi, x_lo:x_hi]
    yy, xx = np.mgrid[y_lo:y_hi, x_lo:x_hi]
    use = np.isfinite(data) & ~excluded[y_lo:y_hi, x_lo:x_hi]

    if np.sum(use) < 50 or not np.isfinite(image[py, px]):
        return None

    # first guesses: background from the cutout edge, height of the peak above it
    edge = np.zeros(data.shape, dtype=bool)
    edge[[0, -1], :] = True
    edge[:, [0, -1]] = True
    edge_values = data[edge & use]
    b0 = float(np.median(edge_values)) if edge_values.size else float(np.nanmedian(data))
    peak = float(image[py, px])
    height = peak - b0

    if not height > 0:
        return None

    # saturation: a flat top
    plateau = use & (data >= peak - 0.02 * height)
    saturated = bool(np.sum(plateau) >= 3)
    core = np.zeros(data.shape, dtype=bool)

    if saturated:
        core = binary_dilation(plateau, iterations=2) & use
        x0, y0 = float(np.mean(xx[plateau])), float(np.mean(yy[plateau]))
    else:
        x0, y0 = float(px), float(py)

    # width guess from the area above half the height
    n_half = max(int(np.sum(use & (data > b0 + 0.5 * height))), 1)
    fwhm_guess = max(2.0 * np.sqrt(n_half / np.pi), 1.0)
    beta_guess = 2.5
    alpha_guess = fwhm_guess / (2.0 * np.sqrt(2.0 ** (1.0 / beta_guess) - 1.0))

    # fit only where the source dominates: out to where the first guess
    # falls to 5 noise sigmas (at least 6 px, beyond a saturated core), so
    # the galaxy light of the rest of the cutout does not pull the fit
    fit_radius = moffat_radius(
        height * (1.5 if saturated else 1.0), alpha_guess, beta_guess, 5.0 * noise
    )
    if saturated and np.any(core):
        fit_radius += float(np.max(np.hypot(xx[core] - x0, yy[core] - y0)))
    fit_radius = float(np.clip(fit_radius, 6.0, halfsize))
    fit_pixels = use & ~core & (np.hypot(xx - x0, yy - y0) <= fit_radius)

    if np.sum(fit_pixels) < 50:
        return None

    x_fit, y_fit, d_fit = xx[fit_pixels], yy[fit_pixels], data[fit_pixels]
    sigma = np.sqrt(noise**2 + (0.1 * np.clip(d_fit - b0, 0, None)) ** 2)

    # a saturated star is at least as high as its flat top; any source
    # explains at least half of its peak height, and its width is at most the
    # cutout (otherwise a compact star can be traded for a broad profile that
    # fits the galaxy light of the cutout; extended sources still come out
    # wider than `max_fwhm`)
    amplitude_min = height if saturated else 0.5 * height
    p0 = [b0, 0.0, 0.0, height * (1.5 if saturated else 1.0), x0, y0,
          alpha_guess, alpha_guess, 0.0, beta_guess]
    lower = [-np.inf, -np.inf, -np.inf, amplitude_min, x0 - 5, y0 - 5,
             0.3, 0.3, -np.pi, BRIGHT_STAR_MIN_BETA]
    upper = [np.inf, np.inf, np.inf, np.inf, x0 + 5, y0 + 5,
             float(halfsize), float(halfsize), np.pi, 10.0]
    p0 = list(np.clip(p0, np.array(lower) + 1e-9, np.array(upper) - 1e-9))

    def residuals(params):
        return (moffat_2d(params, x_fit, y_fit) - d_fit) / sigma

    try:
        result = least_squares(
            residuals, p0, bounds=(lower, upper), loss="soft_l1", f_scale=3.0
        )
    except (ValueError, np.linalg.LinAlgError):
        return None

    if not result.success:
        return None

    params = result.x
    alpha_1, alpha_2, beta = params[6], params[7], params[9]
    alpha_major, alpha_minor = max(alpha_1, alpha_2), min(alpha_1, alpha_2)
    fwhm_major = moffat_fwhm(alpha_major, beta)

    # residual of the fit relative to the source, inside 3 FWHM (at least
    # 5 pixels, so an undersampled core does not decide it alone)
    r = np.hypot(xx - params[4], yy - params[5])
    inner = fit_pixels & (r <= max(3.0 * fwhm_major, 5.0))
    if np.sum(inner) < 5:
        # e.g. a star cut by the frame edge
        inner = fit_pixels
    model = moffat_2d(params, xx, yy)
    plane = params[0] + params[1] * (xx - params[4]) + params[2] * (yy - params[5])
    source_flux = np.sum((model - plane)[inner])
    residual = (
        float(np.sum(np.abs(data - model)[inner]) / source_flux)
        if source_flux > 0
        else np.inf
    )

    core_full = np.zeros(image.shape, dtype=bool)
    core_full[y_lo:y_hi, x_lo:x_hi] = core

    return {
        "params": params,
        "x": float(params[4]),
        "y": float(params[5]),
        "amplitude": float(params[3]),
        "alpha_major": float(alpha_major),
        "beta": float(beta),
        "fwhm": float(fwhm_major),
        "axis_ratio": float(alpha_minor / alpha_major),
        "residual": residual,
        "saturated": saturated,
        "peak": peak,
        "core": core_full,
    }


def _not_star_like(fit, max_fwhm, min_axis_ratio, max_residual):
    """Reasons why the fitted source `fit` is not star-like (empty: star-like)."""
    reasons = []
    if fit["beta"] <= BRIGHT_STAR_MIN_STAR_BETA:
        reasons.append(
            f"beta {fit['beta']:.2f} <= {BRIGHT_STAR_MIN_STAR_BETA:g} (extended wings)"
        )
    if fit["fwhm"] > max_fwhm:
        reasons.append(f"FWHM {fit['fwhm']:.1f} > {max_fwhm:g} px")
    if fit["axis_ratio"] < min_axis_ratio:
        reasons.append(f"axis ratio {fit['axis_ratio']:.2f} < {min_axis_ratio:g}")
    if not fit["residual"] <= max_residual:
        reasons.append(f"fit residual {fit['residual']:.2f} > {max_residual:g}")
    return reasons


def _star_radius(fit, noise, level, max_radius):
    """
    Removal radius of the star `fit`: where its profile falls to
    `level` * `noise`, at least 1.5 FWHM (and the saturated core plus one
    FWHM), at most `max_radius`.
    """
    radius = moffat_radius(fit["amplitude"], fit["alpha_major"], fit["beta"], level * noise)
    radius = max(radius, 1.5 * fit["fwhm"])

    if fit["saturated"] and np.any(fit["core"]):
        cy, cx = np.nonzero(fit["core"])
        core_radius = float(np.max(np.hypot(cx - fit["x"], cy - fit["y"])))
        radius = max(radius, core_radius + fit["fwhm"])

    return float(min(radius, max_radius))


def find_bright_stars(
    image,
    threshold_sigma=BRIGHT_STAR_SIGMA,
    max_fwhm=BRIGHT_STAR_MAX_FWHM,
    min_axis_ratio=BRIGHT_STAR_MIN_AXIS_RATIO,
    max_residual=BRIGHT_STAR_MAX_RESIDUAL,
    level=BRIGHT_STAR_LEVEL,
    max_radius=BRIGHT_STAR_MAX_RADIUS,
    fit_halfsize=BRIGHT_STAR_FIT_HALFSIZE,
):
    """
    Bright sources of `image`, fitted and classified (no pixels are changed).

    Candidates are the connected regions above `threshold_sigma` robust sigmas
    above the median of the frame (`bright_source_threshold`), one per region
    at its brightest pixel, brightest first. Each is fitted
    (`_fit_bright_star`, the other bright regions left out) and classified as
    star-like or not (`_not_star_like`).

    Returns
    -------
    dict
        ``threshold``, ``noise`` (`small_scale_noise`), ``bright`` (mask of
        the bright regions, grown by 3 pixels) and ``sources``: per candidate
        the fit (see `_fit_bright_star`, ``params`` None if the fit failed),
        ``star_like``, ``reason`` (why not star-like), ``radius`` (removal
        radius if star-like, else 0), ``removed`` (False, set by the callers)
        and ``note`` (how the removal was decided, set by the callers).
    """
    from scipy.ndimage import label as label_regions, binary_dilation

    image = np.asarray(image, dtype=float)
    finite = np.isfinite(image)
    threshold = bright_source_threshold(image, threshold_sigma=threshold_sigma)
    noise = small_scale_noise(image)
    info = {"threshold": threshold, "noise": noise, "sources": [],
            "bright": np.zeros(image.shape, dtype=bool)}

    if not np.isfinite(threshold) or not np.isfinite(noise) or noise <= 0:
        return info

    above = finite & (image > threshold)
    regions, n_regions = label_regions(above)
    info["bright"] = binary_dilation(above, iterations=3)

    peaks = []
    for index in range(1, n_regions + 1):
        values = np.where(regions == index, image, -np.inf)
        py, px = np.unravel_index(np.argmax(values), image.shape)
        peaks.append((index, int(px), int(py), float(image[py, px])))
    peaks.sort(key=lambda p: -p[3])

    for index, px, py, peak in peaks:
        own = binary_dilation(regions == index, iterations=3)
        fit = _fit_bright_star(image, (px, py), info["bright"] & ~own, noise, int(fit_halfsize))
        info["sources"].append(
            _classified_source(fit, px, py, peak, noise, max_fwhm, min_axis_ratio,
                               max_residual, level, max_radius)
        )

    return info


def _classified_source(fit, px, py, peak, noise, max_fwhm, min_axis_ratio,
                       max_residual, level, max_radius):
    """Source dict of `find_bright_stars` from a fit (None: failed) at pixel (px, py)."""
    if fit is None:
        return {"x": float(px), "y": float(py), "peak": peak, "params": None,
                "saturated": False, "star_like": False, "reason": "fit failed",
                "radius": 0.0, "removed": False, "note": ""}

    reasons = _not_star_like(fit, max_fwhm, min_axis_ratio, max_residual)
    source = dict(fit)
    source.update(
        star_like=not reasons,
        reason="; ".join(reasons),
        radius=_star_radius(fit, noise, level, max_radius) if not reasons else 0.0,
        removed=False,
        note="",
    )
    return source


def smooth_bright_stars(image, sources):
    """
    Replace the removed `sources` (``removed`` True, ``x``, ``y``, ``radius``)
    of `image` by a smooth estimate of their surroundings.

    The replacement is a normalised gaussian convolution (sigma = half the
    radius, at least 3 pixels) of the frame without all removed sources, so
    the galaxy light around a star continues smoothly through it. It is
    blended in with a cosine taper from the radius to the radius plus
    max(3, radius / 4) pixels, so no edge is left for the band-pass filters
    of the methods. Structure under the star is lost. NaN pixels stay NaN.

    Returns a copy of `image`.
    """
    image = np.asarray(image, dtype=float)
    filtered = image.copy()
    removed = [s for s in sources if s["removed"] and s["radius"] > 0]

    if not removed:
        return filtered

    finite = np.isfinite(image)
    yy, xx = np.indices(image.shape)
    tapers = [max(3.0, 0.25 * s["radius"]) for s in removed]

    excluded = np.zeros(image.shape, dtype=bool)
    for source, taper in zip(removed, tapers):
        excluded |= np.hypot(xx - source["x"], yy - source["y"]) <= source["radius"] + taper

    weights = (finite & ~excluded).astype(float)
    values = np.where(finite & ~excluded, image, 0.0)

    for source, taper in zip(removed, tapers):
        sigma = max(3.0, 0.5 * source["radius"])
        numerator = gaussian_filter(values, sigma, mode="constant")
        denominator = gaussian_filter(weights, sigma, mode="constant")
        fill = np.where(denominator > 1e-3, numerator / np.maximum(denominator, 1e-3), np.nan)

        r = np.hypot(xx - source["x"], yy - source["y"])
        blend = np.clip((r - source["radius"]) / taper, 0.0, 1.0)
        weight = 0.5 * (1.0 + np.cos(np.pi * blend))  # 1 inside, 0 beyond the taper
        weight[r > source["radius"] + taper] = 0.0

        replace = finite & (weight > 0) & np.isfinite(fill)
        filtered[replace] = (
            weight[replace] * fill[replace] + (1.0 - weight[replace]) * filtered[replace]
        )

    return filtered


def _log_source(logger, prefix, source, noise, level):
    """One log line per bright source of the filter."""
    if logger is None:
        return
    if source["params"] is None:
        text = f"source at ({source['x']:.1f}, {source['y']:.1f}): fit failed"
    else:
        text = (
            f"source at ({source['x']:.1f}, {source['y']:.1f}): peak {source['peak']:.4g}"
            f"{' (saturated)' if source['saturated'] else ''}, Moffat FWHM "
            f"{source['fwhm']:.2f} px, beta {source['beta']:.2f}, axis ratio "
            f"{source['axis_ratio']:.2f}, fit residual {source['residual']:.2f}"
        )
        if not source["star_like"]:
            text += f", not star-like ({source['reason']})"
    if source["removed"]:
        text += f" - removed out to {source['radius']:.1f} px"
        if source["note"]:
            text += f" ({source['note']})"
    else:
        text += " - kept"
    logger.info(prefix + text + ".")


def remove_bright_stars(
    image,
    threshold_sigma=BRIGHT_STAR_SIGMA,
    max_fwhm=BRIGHT_STAR_MAX_FWHM,
    min_axis_ratio=BRIGHT_STAR_MIN_AXIS_RATIO,
    max_residual=BRIGHT_STAR_MAX_RESIDUAL,
    level=BRIGHT_STAR_LEVEL,
    max_radius=BRIGHT_STAR_MAX_RADIUS,
    fit_halfsize=BRIGHT_STAR_FIT_HALFSIZE,
    logger=None,
    label="",
):
    """
    Remove the bright stars of a single frame: `find_bright_stars`, then
    `smooth_bright_stars` of the star-like sources. For the two frames of an
    alignment use `remove_bright_stars_pair`, which removes the same stars
    from both.

    Returns
    -------
    filtered : np.ndarray
        Copy of `image` with the stars smoothed down to the background.
    info : dict
        See `find_bright_stars`.
    """
    info = find_bright_stars(
        image, threshold_sigma, max_fwhm, min_axis_ratio, max_residual, level,
        max_radius, fit_halfsize,
    )
    prefix = f"Bright star filter ({label}): " if label else "Bright star filter: "

    for source in info["sources"]:
        source["removed"] = source["star_like"]
        _log_source(logger, prefix, source, info["noise"], level)

    return smooth_bright_stars(image, info["sources"]), info


def remove_bright_stars_pair(
    reference,
    image,
    threshold_sigma=BRIGHT_STAR_SIGMA,
    max_fwhm=BRIGHT_STAR_MAX_FWHM,
    min_axis_ratio=BRIGHT_STAR_MIN_AXIS_RATIO,
    max_residual=BRIGHT_STAR_MAX_RESIDUAL,
    level=BRIGHT_STAR_LEVEL,
    max_radius=BRIGHT_STAR_MAX_RADIUS,
    fit_halfsize=BRIGHT_STAR_FIT_HALFSIZE,
    match_radius=BRIGHT_STAR_MATCH_RADIUS,
    logger=None,
    labels=("reference", "input"),
):
    """
    Find the bright stars of the two frames of an alignment, measure their
    shape by fitting, and smooth them down to the background in both frames.

    1. `find_bright_stars` in each frame: candidates above `threshold_sigma`
       robust sigmas, each fitted with an elliptical Moffat profile (a
       saturated core is left out of the fit) and classified as star-like
       (FWHM at most `max_fwhm`, axis ratio at least `min_axis_ratio`, fit
       residual at most `max_residual`, Moffat power above
       `BRIGHT_STAR_MIN_STAR_BETA`).
    2. A source that is star-like in either frame is removed from both, so
       the two frames keep the same structure: the nearest candidate of the
       other frame within `match_radius` pixels is its counterpart; without
       one, a profile is fitted at the brightest pixel within `match_radius`
       of the star in the other frame (the star can be below the threshold
       there). The removal radius is where the fitted profile falls to `level`
       noise sigmas (at most `max_radius`); a star removed from both frames
       gets the same radius in both, the larger of the two if it is star-like
       in both, else that of the star-like frame, so the two frames are
       smoothed over the same area.
    3. `smooth_bright_stars` in both frames.

    Parameters
    ----------
    reference, image : np.ndarray
        The two frames of the alignment (same shape, same grid).
    threshold_sigma, max_fwhm, min_axis_ratio, max_residual, level,
    max_radius, fit_halfsize, match_radius : float
        See above (defaults: the ``BRIGHT_STAR_*`` constants of this module).
    logger : optional
        Logger for the per-source log lines.
    labels : tuple of str
        Names of the two frames in the log lines.

    Returns
    -------
    filtered_reference, filtered_image : np.ndarray
        Copies of the frames with the stars removed.
    infos : tuple of dict
        `find_bright_stars` of each frame, with ``removed``, ``radius`` and
        ``note`` set for every removed source (counterparts fitted in step 2
        are appended to ``sources``).
    """
    frames = (np.asarray(reference, dtype=float), np.asarray(image, dtype=float))
    settings = (max_fwhm, min_axis_ratio, max_residual, level, max_radius)
    infos = tuple(
        find_bright_stars(frame, threshold_sigma, *settings, fit_halfsize)
        for frame in frames
    )

    def counterpart(b, star):
        """Counterpart of `star` (of the other frame) in frame `b`, or None."""
        best, best_distance = None, match_radius
        for source in infos[b]["sources"]:
            distance = np.hypot(source["x"] - star["x"], source["y"] - star["y"])
            if distance <= best_distance:
                best, best_distance = source, distance
        if best is not None:
            return best

        # not a candidate in frame b: fit at its brightest pixel near the star
        frame = frames[b]
        yy, xx = np.indices(frame.shape)
        near = np.isfinite(frame) & (np.hypot(xx - star["x"], yy - star["y"]) <= match_radius)
        if not np.any(near) or not np.isfinite(infos[b]["noise"]):
            return None
        py, px = np.unravel_index(np.argmax(np.where(near, frame, -np.inf)), frame.shape)
        fit = _fit_bright_star(frame, (int(px), int(py)), infos[b]["bright"],
                               infos[b]["noise"], int(fit_halfsize))
        source = _classified_source(fit, px, py, float(frame[py, px]), infos[b]["noise"], *settings)
        infos[b]["sources"].append(source)
        return source

    for a in (0, 1):
        b = 1 - a
        for star in [s for s in infos[a]["sources"] if s["star_like"]]:
            star["removed"] = True
            other = counterpart(b, star)

            if other is None or other["removed"]:
                continue

            other["removed"] = True
            if other["star_like"]:
                # the same area in both frames: the larger of the two radii
                radius = max(star["radius"], other["radius"])
                star["radius"] = other["radius"] = radius
                other["note"] = "star-like in both frames"
                if not star["note"]:
                    star["note"] = "star-like in both frames"
            else:
                # the radius (and, without a fit, the position) of the star-like frame
                other["radius"] = star["radius"]
                if other["params"] is None:
                    other["x"], other["y"] = star["x"], star["y"]
                other["note"] = f"star-like in the {labels[a]}"

    filtered = []
    for frame, info, label in zip(frames, infos, labels):
        prefix = f"Bright star filter ({label}): "
        for source in info["sources"]:
            _log_source(logger, prefix, source, info["noise"], level)
        filtered.append(smooth_bright_stars(frame, info["sources"]))

    if logger:
        n_removed = sum(s["removed"] for info in infos for s in info["sources"])
        if not any(info["sources"] for info in infos):
            logger.info(
                f"Bright star filter: no pixels above median + {threshold_sigma:g} "
                f"robust sigma in either frame, nothing removed."
            )
        else:
            logger.info(f"Bright star filter: {n_removed} source(s) removed in the two frames.")

    return filtered[0], filtered[1], infos



# --------------------------------------------------------------------------
# Star-free area (FFT and OpticalFlow science alignments)
# --------------------------------------------------------------------------
# the largest star-free rectangle is used if it covers at least this fraction
# of the largest rectangle that is valid (finite) in both frames, and is at
# least STAR_FREE_MIN_SIZE pixels on each side; otherwise the stars are
# smoothed away on the whole frame (`smooth_bright_stars`)
STAR_FREE_MIN_FRACTION = 0.4
STAR_FREE_MIN_SIZE = 100


def largest_rectangle(mask):
    """
    Largest axis-aligned rectangle of True pixels in `mask` (row by row
    histogram of the column heights and a stack, O(ny * nx)).

    Returns
    -------
    tuple
        (y0, y1, x0, x1), the rectangle is mask[y0:y1, x0:x1]; (0, 0, 0, 0) if
        `mask` has no True pixel.
    """
    mask = np.asarray(mask, dtype=bool)
    ny, nx = mask.shape
    heights = np.zeros(nx, dtype=int)
    best, best_area = (0, 0, 0, 0), 0

    for y in range(ny):
        heights = np.where(mask[y], heights + 1, 0)
        stack = []  # columns with increasing heights

        for x in range(nx + 1):
            height = heights[x] if x < nx else 0
            while stack and heights[stack[-1]] >= height:
                top = stack.pop()
                left = stack[-1] + 1 if stack else 0
                area = heights[top] * (x - left)
                if area > best_area:
                    best_area = area
                    best = (y - heights[top] + 1, y + 1, left, x)
            stack.append(x)

    return best


def star_free_rectangle(
    reference,
    image,
    infos,
    min_fraction=STAR_FREE_MIN_FRACTION,
    min_size=STAR_FREE_MIN_SIZE,
):
    """
    The largest rectangle that is finite in both frames and outside the
    removal disks of all removed stars of `infos` (from
    `remove_bright_stars_pair`).

    Returns
    -------
    crop : tuple or None
        (y0, y1, x0, x1), or None if the rectangle is too small: less than
        `min_fraction` of the largest rectangle that is finite in both frames,
        or less than `min_size` pixels on a side.
    rectangle : tuple
        The largest star-free rectangle (also when it is too small).
    fraction : float
        Its area over the area of the largest finite rectangle.
    """
    finite = np.isfinite(reference) & np.isfinite(image)
    free = finite.copy()
    yy, xx = np.indices(finite.shape)

    for info in infos:
        for source in info["sources"]:
            if source["removed"] and source["radius"] > 0:
                free &= np.hypot(xx - source["x"], yy - source["y"]) > source["radius"]

    rectangle = largest_rectangle(free)
    y0, y1, x0, x1 = rectangle
    fy0, fy1, fx0, fx1 = largest_rectangle(finite)
    full_area = (fy1 - fy0) * (fx1 - fx0)
    fraction = (y1 - y0) * (x1 - x0) / full_area if full_area > 0 else 0.0

    if fraction < min_fraction or min(y1 - y0, x1 - x0) < min_size:
        return None, rectangle, fraction

    return rectangle, rectangle, fraction
