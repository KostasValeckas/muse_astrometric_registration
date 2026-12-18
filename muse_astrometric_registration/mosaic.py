"""
Mosaic QA of a whole run: the final difference image of the whole observation.

All exposures with a result in the output table are combined on one north-up
grid (TAN, MUSE pixel scale) twice: with their original WCS ("before") and with
their WCS corrected by the table ("after"), and both are compared with the
reference, in the same panels as the final difference images of the exposures.

The corrected WCS is built from the table alone, the way the ESO MUSE pipeline
applies it (see ``docs/output.rst``, offset convention): CRVAL - (RA_OFFSET,
DEC_OFFSET), and the CD matrix rotated by ROTANGLE about CRPIX (the pointing
position), as an added DROT POSANG does in ``muse_wcs_apply_cd``. The "after"
mosaic is therefore what the MUSE pipeline / pymusepipe would make of the table,
an end-to-end check of its convention. Tables written before the convention
change (no OFFCONV keyword) are applied in the old convention, with the
rotation about CRPIX instead of the centre of the common frame (a difference of
<~0.1 px).

Exposures without a result are left out of both mosaics (drawn as red dashed
outlines). With FLUX_SCALE / BACKGROUND in the table (``--scale-ref``), every
exposure is first put on a common flux scale (``FLUX_SCALE * (exposure +
BACKGROUND)``, divided by the median FLUX_SCALE, so the mosaic stays in MUSE
units). The reference is then matched to the "after" mosaic with one fit of
``reference = FLUX_SCALE * (mosaic + BACKGROUND)`` (``flux.fit_flux_normalisation``)
and shown on the flux scale of the mosaic; the same reference is used for
"before". If the fit is not usable, both are normalised to their maximum, as
the final difference images without ``--scale-ref``.

Written to `out_dir`:

- ``difference_image_mosaic_{name}.webp``: the QA plot,
- ``mosaic_{name}.fits``: extensions BEFORE, AFTER (the mosaics, MUSE units),
  REFERENCE (the reference on the mosaic grid, in its own unit; the fit is in
  the header, MOSFSCAL / MOSBKGND) and NEXP_AFTER (exposures per pixel).
"""

import pathlib

import numpy as np
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS

# margin (pixels) of the cutout of the mosaic grid each exposure is reprojected on
CUTOUT_MARGIN = 3

# size and resolution of the QA plot (save_QA_plot lowers the dpi if needed)
MOSAIC_FIGSIZE = (24, 16)
MOSAIC_DPI = 150

# colour scale percentiles of the image panels (as plot_difference_image)
V_LOWER_PER, V_UPPER_PER = 15, 85


def corrected_wcs(wcs, ra_offset, dec_offset, rotangle, muse_convention=True):
    """
    WCS of an exposure corrected by a row of the output table.

    ESO MUSE pipeline convention (`muse_convention`): CRVAL - (RA_OFFSET,
    DEC_OFFSET) and CD' = R(-ROTANGLE) CD (the rotation of an added DROT POSANG
    in ``muse_wcs_apply_cd``, about CRPIX). Old convention (tables without
    OFFCONV): CRVAL + offsets, and the rotation with the opposite sign (about
    CRPIX here, not about the centre of the common frame).

    Parameters
    ----------
    wcs : astropy.wcs.WCS
        Original WCS of the exposure.
    ra_offset, dec_offset, rotangle : float
        Values of the table (degrees).
    muse_convention : bool
        True for tables with OFFCONV = 'MUSE'.

    Returns
    -------
    astropy.wcs.WCS
        The corrected (celestial) WCS.
    """

    wcs = wcs.celestial
    sign = 1.0 if muse_convention else -1.0

    crval = np.array(wcs.wcs.crval, dtype=float) - sign * np.array(
        [ra_offset, dec_offset], dtype=float
    )

    angle = np.radians(-sign * rotangle)
    rotation = np.array(
        [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
    )
    cd = rotation @ wcs.pixel_scale_matrix

    # rebuild the header with a CD matrix only (no PC / CDELT)
    header = wcs.to_header()
    for key in list(header.keys()):
        if key.startswith(("PC", "CD", "CDELT", "CROTA")):
            del header[key]
    for i in range(2):
        for j in range(2):
            header[f"CD{i+1}_{j+1}"] = cd[i, j]
    header["CRVAL1"], header["CRVAL2"] = crval

    return WCS(header)


def _corners(wcs, shape):
    """Sky (RA, Dec) of the corners of a frame of `shape` (ny, nx) with `wcs`."""
    ny, nx = shape
    x = np.array([-0.5, nx - 0.5, nx - 0.5, -0.5])
    y = np.array([-0.5, -0.5, ny - 0.5, ny - 0.5])
    return wcs.pixel_to_world_values(x, y)


def _outline(grid_wcs, wcs, shape):
    """Closed outline (x, y) of a frame on the mosaic grid."""
    x, y = grid_wcs.world_to_pixel_values(*_corners(wcs, shape))
    return np.append(x, x[0]), np.append(y, y[0])


def _add_to_mosaic(total, count, image, wcs, grid_wcs, logger=None):
    """Reproject `image` (with `wcs`) on its cutout of the mosaic grid and add it to `total` / `count`."""

    from muse_astrometric_registration.geometry import reproject_image_to_target_wcs

    ny_grid, nx_grid = total.shape
    x, y = grid_wcs.world_to_pixel_values(*_corners(wcs, image.shape))

    x0 = max(int(np.floor(np.min(x))) - CUTOUT_MARGIN, 0)
    x1 = min(int(np.ceil(np.max(x))) + CUTOUT_MARGIN + 1, nx_grid)
    y0 = max(int(np.floor(np.min(y))) - CUTOUT_MARGIN, 0)
    y1 = min(int(np.ceil(np.max(y))) + CUTOUT_MARGIN + 1, ny_grid)

    if x1 <= x0 or y1 <= y0:
        return

    cutout_wcs = grid_wcs.deepcopy()
    cutout_wcs.wcs.crpix = cutout_wcs.wcs.crpix - np.array([x0, y0])

    reprojected, _ = reproject_image_to_target_wcs(
        image, wcs, cutout_wcs, shape_out=(y1 - y0, x1 - x0)
    )

    finite = np.isfinite(reprojected)
    total[y0:y1, x0:x1][finite] += reprojected[finite]
    count[y0:y1, x0:x1][finite] += 1


def _robust_rms(values):
    """1.4826 x median absolute deviation of the finite `values`."""
    values = values[np.isfinite(values)]
    if values.size == 0:
        return np.nan
    return float(1.4826 * np.median(np.abs(values - np.median(values))))


def _contour_panel(ax, reference, frame, title, shared_levels, n_levels=3):
    """Contours of `reference` (red) and `frame` (blue), as ``_plot_contour_overlay`` (origin lower)."""

    reference_levels = np.unique(
        np.nanpercentile(reference, np.linspace(60, 99, n_levels))
    )
    for image, colour in ((reference, "red"), (frame, "blue")):
        levels = (
            reference_levels
            if shared_levels
            else np.unique(np.nanpercentile(image, np.linspace(60, 99, n_levels)))
        )
        if len(levels) < 2:
            continue
        ax.contour(image, levels=levels, colors=colour, linewidths=0.6)
    ax.set_title(title)


def plot_mosaic_difference(
    table_file,
    config,
    input_dir,
    reference_file,
    out_dir,
    name,
    logger=None,
):
    """
    Make the mosaic QA of a finished run, see the module docstring.

    Parameters
    ----------
    table_file : str or pathlib.Path
        Output table of the run (single method or hybrid).
    config : dict
        Configuration of the run (rows of the table in its order).
    input_dir : str
        Directory of the exposures.
    reference_file : str
        The reference image.
    out_dir : str or pathlib.Path
        Where the plot and the FITS file are written.
    name : str
        Method name for the file names and the title (e.g. "Hybrid", "FFT").

    Returns
    -------
    pathlib.Path or None
        The QA plot, or None if no exposure has a result.
    """

    import matplotlib.pyplot as plt
    from reproject.mosaicking import find_optimal_celestial_wcs
    import astropy.units as u

    from muse_astrometric_registration.IO import (
        read_fits_image,
        extract_image_wcs,
        save_QA_plot,
        has_muse_offset_convention,
        QA_EXTENSION,
    )
    from muse_astrometric_registration.geometry import reproject_image_to_target_wcs
    from muse_astrometric_registration.flux import fit_flux_normalisation
    from muse_astrometric_registration.stats import masked_ncc

    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    table = Table.read(table_file, mask_invalid=False)
    muse_convention = has_muse_offset_convention(table)

    if logger:
        logger.info(f"Mosaic QA: {table_file}")
        if not muse_convention:
            logger.warning(
                "Mosaic QA: the table has no OFFCONV = 'MUSE' keyword, its offsets "
                "are applied in the old convention."
            )

    has_flux = all(c in table.colnames for c in ("FLUX_SCALE", "BACKGROUND"))

    # ------------------------------------------------------------------
    # the exposures, in the order of the rows of the table
    # ------------------------------------------------------------------

    exposures = []  # (pointing, path, row)
    for pointing, entries in config.items():
        if pointing == "headers":
            continue
        for entry in entries:
            exposures.append((pointing, pathlib.Path(input_dir) / entry[2], entry[1]))

    if len(exposures) != len(table):
        raise ValueError(
            f"The table has {len(table)} rows, the configuration {len(exposures)} "
            f"exposures."
        )

    used = []  # (pointing, image, original wcs, corrected wcs, scale)
    missing = []  # (pointing, shape, wcs)

    for row, (pointing, path, date_obs) in enumerate(exposures):

        if str(table["DATE_OBS"][row]).strip() != str(date_obs).strip() and logger:
            logger.warning(
                f"Mosaic QA: row {row} has DATE_OBS {table['DATE_OBS'][row]}, the "
                f"configuration {date_obs}."
            )

        wcs = extract_image_wcs(path, logger=logger, wcs_extension=1)
        read = read_fits_image(path, logger=logger, data_extension=1)
        if wcs is None or read is None:
            if logger:
                logger.warning(f"Mosaic QA: could not read {path}, left out.")
            continue
        image = np.asarray(read[0], dtype=float)
        wcs = wcs.celestial

        values = [
            float(table[c][row]) for c in ("RA_OFFSET", "DEC_OFFSET", "ROTANGLE")
        ]
        if not np.all(np.isfinite(values)):
            missing.append((pointing, image.shape, wcs))
            continue

        # common flux scale of the exposures (see the module docstring)
        scale = None
        if has_flux:
            flux_scale, background = float(table["FLUX_SCALE"][row]), float(
                table["BACKGROUND"][row]
            )
            if np.isfinite(flux_scale) and np.isfinite(background):
                scale = (flux_scale, background)
            elif logger:
                logger.warning(
                    f"Mosaic QA: no FLUX_SCALE for {path.name}, used unscaled."
                )

        used.append(
            (
                pointing,
                image,
                wcs,
                corrected_wcs(wcs, *values, muse_convention=muse_convention),
                scale,
            )
        )

    if not used:
        if logger:
            logger.warning("Mosaic QA: no exposure has a result, no mosaic.")
        return None

    # ------------------------------------------------------------------
    # the mosaic grid and the mosaics
    # ------------------------------------------------------------------

    pixel_scale = float(np.mean(np.abs(np.diag(used[0][2].pixel_scale_matrix))))
    grid_wcs, grid_shape = find_optimal_celestial_wcs(
        [(image.shape, w) for _, image, wcs, corrected, _ in used for w in (wcs, corrected)]
        + [(shape, wcs) for _, shape, wcs in missing],
        resolution=pixel_scale * u.deg,
    )

    if logger:
        logger.info(
            f"Mosaic QA: {len(used)} exposures with a result, {len(missing)} without; "
            f"grid {grid_shape[1]} x {grid_shape[0]} px of {pixel_scale * 3600:.3f} "
            f"arcsec."
        )

    scales = [s[0] for *_, s in used if s is not None]
    median_scale = float(np.median(scales)) if scales else 1.0

    mosaics = {}
    n_exposures = None
    for key, index in (("BEFORE", 2), ("AFTER", 3)):
        total = np.zeros(grid_shape)
        count = np.zeros(grid_shape)
        for entry in used:
            image = entry[1]
            if entry[4] is not None:
                flux_scale, background = entry[4]
                image = flux_scale * (image + background) / median_scale
            _add_to_mosaic(total, count, image, entry[index], grid_wcs, logger=logger)
        with np.errstate(invalid="ignore", divide="ignore"):
            mosaics[key] = np.where(count > 0, total / count, np.nan)
        n_exposures = count

    reference_data, reference_hdul = read_fits_image(reference_file, logger=logger)
    reference_wcs = extract_image_wcs(reference_file, logger=logger).celestial
    reference, _ = reproject_image_to_target_wcs(
        np.asarray(reference_data, dtype=float),
        reference_wcs,
        grid_wcs,
        shape_out=grid_shape,
    )

    # one flux match of the reference to the "after" mosaic, used for both. The
    # reference is first brought to the level of the mosaic (ratio of the 99th
    # percentiles): without --scale-ref it is in its own unit, orders of
    # magnitude off, and the fit does not converge
    with np.errstate(invalid="ignore", divide="ignore"):
        prescale = float(
            np.nanpercentile(mosaics["AFTER"], 99) / np.nanpercentile(reference, 99)
        )
    if not (np.isfinite(prescale) and prescale > 0):
        prescale = 1.0
    flux_scale, background = fit_flux_normalisation(
        mosaics["AFTER"], reference * prescale, logger=logger, name="(mosaic)"
    )
    flux_scale = flux_scale / prescale
    flux_matched = bool(np.isfinite(flux_scale))

    # ------------------------------------------------------------------
    # FITS file
    # ------------------------------------------------------------------

    header = grid_wcs.to_header()
    hdus = [fits.PrimaryHDU()]
    for key in ("BEFORE", "AFTER"):
        hdus.append(fits.ImageHDU(mosaics[key].astype(np.float32), header=header, name=key))
    reference_header = header.copy()
    # (NaN is not allowed in a FITS header: without a usable fit no keywords)
    if flux_matched:
        reference_header["MOSFSCAL"] = (
            flux_scale,
            "reference = MOSFSCAL * (AFTER + MOSBKGND)",
        )
        reference_header["MOSBKGND"] = (background, "see MOSFSCAL")
    hdus.append(
        fits.ImageHDU(reference.astype(np.float32), header=reference_header, name="REFERENCE")
    )
    hdus.append(
        fits.ImageHDU(n_exposures.astype(np.int16), header=header, name="NEXP_AFTER")
    )
    hdus[0].header["TABLE"] = (str(pathlib.Path(table_file).name), "output table")
    hdus[0].header["OFFCONV"] = ("MUSE" if muse_convention else "OLD", "table convention")
    hdus[0].header["NUSED"] = (len(used), "exposures in the mosaics")
    hdus[0].header["NMISSING"] = (len(missing), "exposures without a result")
    fits_file = out_dir / f"mosaic_{name}.fits"
    fits.HDUList(hdus).writeto(fits_file, overwrite=True)

    # ------------------------------------------------------------------
    # QA plot (same panels as the final difference images)
    # ------------------------------------------------------------------

    before, after = mosaics["BEFORE"], mosaics["AFTER"]

    if flux_matched:
        shown_reference = reference / flux_scale - background
    else:
        shown_reference = reference / np.nanmax(reference)
        before = before / np.nanmax(before)
        after = after / np.nanmax(after)

    diff_before = shown_reference - before
    diff_after = shown_reference - after

    # metrics over the pixels covered by both mosaics and the reference
    common = np.isfinite(diff_before) & np.isfinite(diff_after)
    rms = [_robust_rms(d[common]) for d in (diff_before, diff_after)]
    ncc = [
        masked_ncc(np.nan_to_num(shown_reference), np.nan_to_num(m), common)
        if np.any(common)
        else np.nan
        for m in (before, after)
    ]

    fig, axes = plt.subplots(2, 3, figsize=MOSAIC_FIGSIZE)

    ref_lim = np.nanpercentile(shown_reference, (V_LOWER_PER, V_UPPER_PER))
    mos_lim = np.nanpercentile(after, (V_LOWER_PER, V_UPPER_PER))

    for ax, mosaic, when in ((axes[0, 0], before, "Before"), (axes[0, 1], after, "After")):
        ax.imshow(shown_reference, cmap="Reds", vmin=ref_lim[0], vmax=ref_lim[1], origin="lower")
        ax.imshow(mosaic, cmap="Blues", vmin=mos_lim[0], vmax=mos_lim[1], alpha=0.5, origin="lower")
        ax.set_title(f"{when} Alignment (Red = Reference, Blue = Mosaic)")

    if flux_matched:
        limit = np.nanpercentile(np.abs(diff_after), 99)
    for ax, diff, when, r in (
        (axes[1, 0], diff_before, "Before", rms[0]),
        (axes[1, 1], diff_after, "After", rms[1]),
    ):
        if flux_matched:
            shown = ax.imshow(diff, cmap="gray", vmin=-limit, vmax=limit, origin="lower")
            plt.colorbar(shown, ax=ax, fraction=0.046, pad=0.04)
            ax.set_title(
                f"Difference {when} Alignment (robust rms {r:.3g})\n"
                f"(flux scaled, MUSE unit)"
            )
        else:
            ax.imshow(
                diff,
                cmap="gray",
                vmin=np.nanpercentile(diff, V_LOWER_PER),
                vmax=np.nanpercentile(diff, V_UPPER_PER),
                origin="lower",
            )
            ax.set_title(f"Difference {when} Alignment (robust rms {r:.3g})")

    _contour_panel(
        axes[0, 2],
        shown_reference,
        before,
        "Contours Before Alignment (Red = Reference, Blue = Mosaic)",
        flux_matched,
    )
    _contour_panel(
        axes[1, 2],
        shown_reference,
        after,
        "Contours After Alignment (Red = Reference, Blue = Mosaic)",
        flux_matched,
    )

    # outlines: exposures used (thin, by pointing), without a result (red dashed)
    before_axes = (axes[0, 0], axes[1, 0], axes[0, 2])
    after_axes = (axes[0, 1], axes[1, 1], axes[1, 2])
    labels = {}
    for pointing, image, wcs, corrected, _ in used:
        for panels, w in ((before_axes, wcs), (after_axes, corrected)):
            x, y = _outline(grid_wcs, w, image.shape)
            for ax in panels:
                ax.plot(x, y, color="0.3", linewidth=0.4, alpha=0.6)
        x, y = _outline(grid_wcs, corrected, image.shape)
        labels.setdefault(pointing, []).append((np.mean(x[:-1]), np.mean(y[:-1])))
    for pointing, shape, wcs in missing:
        x, y = _outline(grid_wcs, wcs, shape)
        for ax in axes.ravel():
            ax.plot(x, y, color="red", linestyle="--", linewidth=0.8)
        labels.setdefault(pointing, []).append((np.mean(x[:-1]), np.mean(y[:-1])))
    for pointing, centres in labels.items():
        cx, cy = np.mean(centres, axis=0)
        for ax in axes[:, :2].ravel():
            ax.text(cx, cy, str(pointing), color="black", fontsize=7, ha="center", va="center")

    for ax in axes.ravel():
        ax.set_aspect("equal")
        ax.set_xlim(-0.5, grid_shape[1] - 0.5)
        ax.set_ylim(-0.5, grid_shape[0] - 0.5)
        ax.set_xlabel("X Pixel (north up, east left)")
        ax.set_ylabel("Y Pixel")

    convention = (
        "offsets applied as the ESO MUSE pipeline does"
        if muse_convention
        else "offsets applied in the old convention (table without OFFCONV)"
    )
    flux_text = (
        f"reference = {flux_scale:.4g} x (mosaic + {background:.4g})"
        if flux_matched
        else "frames normalised to their maximum (no flux fit)"
    )
    fig.suptitle(
        f"Mosaic of the whole observation, method: {name} ({convention})\n"
        f"{len(used)} exposures used, {len(missing)} without a result (red dashed); "
        f"robust rms of the difference {rms[0]:.3g} -> {rms[1]:.3g}, "
        f"NCC with the reference {ncc[0]:.4f} -> {ncc[1]:.4f}\n{flux_text}"
    )

    plot_file = out_dir / f"difference_image_mosaic_{name}.{QA_EXTENSION}"
    save_QA_plot(fig, plot_file, dpi=MOSAIC_DPI, bbox_inches="tight")
    plt.close(fig)

    if logger:
        logger.info(
            f"Mosaic QA: robust rms of the difference {rms[0]:.4g} -> {rms[1]:.4g}, "
            f"NCC {ncc[0]:.5f} -> {ncc[1]:.5f}; saved {plot_file} and {fits_file}"
        )

    return plot_file
