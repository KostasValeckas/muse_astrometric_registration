"""Module for reprojections and WCS conversions."""

import numpy as np
from astropy.wcs import WCS
from reproject import reproject_interp, reproject_exact, reproject_adaptive
from muse_astrometric_registration.filters import estimate_nan_window


def make_window_wcs(wcs, shape, window, oversample_factor=1):
    """
    Slice `wcs` (for an image of `shape`) to the window (top, bottom, left, right),
    then oversample. Returns (wcs_out, shape_out) on the cropped grid.
    """
    ny, nx = shape
    top, bottom, left, right = (int(w) for w in window)

    wcs_out = wcs.slice((slice(top, ny - bottom), slice(left, nx - right)))
    shape_out = (ny - top - bottom, nx - left - right)

    if oversample_factor > 1:
        if wcs_out.wcs.has_cd():
            wcs_out.wcs.cd = wcs_out.wcs.cd / oversample_factor
        else:
            wcs_out.wcs.cdelt = wcs_out.wcs.cdelt / oversample_factor
        wcs_out.wcs.crpix = (
            np.array(wcs_out.wcs.crpix) - 0.5
        ) * oversample_factor + 0.5
        shape_out = (shape_out[0] * oversample_factor, shape_out[1] * oversample_factor)

    wcs_out.array_shape = shape_out
    return wcs_out, shape_out


# spline order of the interpolation of all reprojections (dithers and
# reference). On real MUSE and reference frames, resampled onto a rotated or
# sub-pixel shifted grid and back, order 5 halves the error of bilinear
# interpolation (0.3 vs 0.65 - 0.8 noise sigmas) and adds no measurable
# position error to stars (<= 0.001 px systematic; bilinear: ~0.01 px), while
# the adaptive and exact methods blur (see docs, "Reprojection").
RESAMPLING_ORDER = 5

# margin (input pixels) kept around the region the target grid needs, when the
# input is cut out before the spline interpolation (a spline reaches a few
# pixels)
RESAMPLING_MARGIN = 20


def interpolate_nan_safe(source_image, source_wcs, target_wcs, shape_out, order=RESAMPLING_ORDER):
    """
    Spline interpolation (`reproject_interp` of `order`) that is safe for NaNs.

    A spline of order > 1 is prefiltered over the whole input, so a single NaN
    (e.g. the NaN corners of a rotated MUSE footprint) would make the whole
    output NaN. The NaNs are therefore filled with the median for the spline,
    and the output is masked again where the bilinear interpolation of the
    valid-pixel mask is below 0.999 (i.e. wherever a NaN pixel contributes).
    The input is first cut down to the region the target grid needs (plus
    `RESAMPLING_MARGIN` pixels), so a large reference is not prefiltered in
    full.

    Returns
    -------
    reprojected_image, footprint : np.ndarray
    """
    source_image = np.asarray(source_image, dtype=float)
    ny_out, nx_out = shape_out

    # input pixels needed: the target grid border mapped onto the input
    edge = np.concatenate(
        [
            np.column_stack([np.arange(nx_out), np.zeros(nx_out)]),
            np.column_stack([np.arange(nx_out), np.full(nx_out, ny_out - 1)]),
            np.column_stack([np.zeros(ny_out), np.arange(ny_out)]),
            np.column_stack([np.full(ny_out, nx_out - 1), np.arange(ny_out)]),
        ]
    )
    world = target_wcs.pixel_to_world_values(edge[:, 0], edge[:, 1])
    x_in, y_in = source_wcs.world_to_pixel_values(*world)
    ny_in, nx_in = source_image.shape
    x0 = int(max(np.floor(np.nanmin(x_in)) - RESAMPLING_MARGIN, 0))
    x1 = int(min(np.ceil(np.nanmax(x_in)) + RESAMPLING_MARGIN + 1, nx_in))
    y0 = int(max(np.floor(np.nanmin(y_in)) - RESAMPLING_MARGIN, 0))
    y1 = int(min(np.ceil(np.nanmax(y_in)) + RESAMPLING_MARGIN + 1, ny_in))

    if x1 <= x0 or y1 <= y0:
        empty = np.full(shape_out, np.nan)
        return empty, np.zeros(shape_out)

    cut = source_image[y0:y1, x0:x1]
    cut_wcs = source_wcs[y0:y1, x0:x1]

    finite = np.isfinite(cut)
    if not np.any(finite):
        return np.full(shape_out, np.nan), np.zeros(shape_out)

    filled = np.where(finite, cut, np.median(cut[finite]))
    reprojected, footprint = reproject_interp(
        (filled, cut_wcs), target_wcs, shape_out=shape_out, order=order
    )
    cover, _ = reproject_interp(
        (finite.astype(float), cut_wcs), target_wcs, shape_out=shape_out, order="bilinear"
    )
    valid = (cover > 0.999) & (footprint > 0)
    reprojected[~valid] = np.nan

    return reprojected, valid.astype(float)


def reproject_image_to_target_wcs(
    source_image,
    source_wcs,
    target_wcs,
    shape_out=None,
    oversample_factor=1,
    method="interpolation",
    logger=None,
    order=RESAMPLING_ORDER,
):
    """
    Reprojects a source image to the WCS of a target image.

    Parameters
    ----------
    source_image : np.ndarray
        The source image data.
    source_wcs : astropy.wcs.WCS
        The WCS of the source image.
    target_wcs : astropy.wcs.WCS
        The WCS of the target image.
    shape_out : tuple, optional
        The shape of the output image. If None, it will be inferred from the target WCS.
    method : str, optional
        The reprojection method to use. Options are 'interpolation', 'exact', or 'adaptive'.
        Default is 'interpolation': spline interpolation of `order`
        (default `RESAMPLING_ORDER` = 5), safe for NaNs (`interpolate_nan_safe`).
    order : int, optional
        Spline order of 'interpolation'.
        See https://reproject.readthedocs.io/en/stable/ for more details (reproject_interp, reproject_adaptive, reproject_exact).

    Returns
    -------
    reprojected_image : np.ndarray
        The reprojected image data.
    footprint : np.ndarray
        The footprint of the reprojected image.
    """

    if shape_out is None:
        shape_out = (target_wcs.array_shape[0], target_wcs.array_shape[1])

    if logger:
        logger.info(
            f"Reprojecting image to target WCS with shape {shape_out} using method '{method}'"
            + (f" (spline order {order})" if method == "interpolation" else "")
            + "..."
        )

    if method == "interpolation":
        reprojected_image, footprint = interpolate_nan_safe(
            source_image, source_wcs, target_wcs, shape_out, order=order
        )
    elif method == "exact":
        reprojected_image, footprint = reproject_exact(
            (source_image, source_wcs), target_wcs, shape_out=shape_out
        )
    elif method == "adaptive":
        reprojected_image, footprint = reproject_adaptive(
            (source_image, source_wcs), target_wcs, shape_out=shape_out
        )
    else:
        if logger:
            logger.error(
                f"Invalid reprojection method: {method}. Choose from 'interpolation', 'exact', or 'adaptive'."
            )
            logger.error("Returning the source image without reprojection...")
            return source_image, np.zeros(shape_out)

    if logger:
        logger.info("Reprojection completed successfully.")

    return reprojected_image, footprint


# the common grid of a pointing is rotated to the field only if the footprint
# of its first dither is rotated by more than this (degrees); below, the grid of
# the first dither is used as it is
GRID_ROTATION_MIN_ANGLE = 1.0


def footprint_angle(image):
    """
    Orientation (degrees) of the footprint of `image` (its finite pixels): the
    angle of the minimum-area rectangle around them (rotating calipers on the
    convex hull), folded into [-45, 45). Positive counter-clockwise in (x, y)
    with y the row. NaN if there are too few finite pixels.
    """
    from scipy.spatial import ConvexHull

    yy, xx = np.nonzero(np.isfinite(image))
    if xx.size < 10:
        return np.nan

    points = np.column_stack([xx, yy]).astype(float)
    try:
        hull = points[ConvexHull(points).vertices]
    except Exception:
        return np.nan

    best_angle, best_area = 0.0, np.inf
    edges = np.diff(np.vstack([hull, hull[:1]]), axis=0)
    for edge in edges:
        angle = np.arctan2(edge[1], edge[0])
        c, s = np.cos(angle), np.sin(angle)
        # hull in the frame of this edge
        u = hull @ np.array([c, s])
        v = hull @ np.array([-s, c])
        area = np.ptp(u) * np.ptp(v)
        if area < best_area:
            best_area, best_angle = area, angle

    # a rectangle looks the same every 90 degrees: fold into [-45, 45)
    return float((np.degrees(best_angle) + 45.0) % 90.0 - 45.0)


def grid_angle_from_header(header, wcs, shape):
    """
    Orientation (degrees) of the MUSE field of view on the pixel grid of a
    frame, from the instrument position angle in its header
    (``HIERARCH ESO INS DROT POSANG``, degrees east of north) and its WCS: the
    direction at that position angle is mapped onto the grid, and its angle
    from the x axis is folded into [-45, 45) (the field is square, the dithers
    of an observing block differ by multiples of 90 degrees). Same convention
    as `footprint_angle`. None if the header has no position angle.
    """
    from astropy.coordinates import SkyCoord
    import astropy.units as u

    posang = None if header is None else header.get("HIERARCH ESO INS DROT POSANG")
    if posang is None:
        return None

    ny, nx = shape
    centre = wcs.pixel_to_world((nx - 1) / 2.0, (ny - 1) / 2.0)
    centre = SkyCoord(centre.ra, centre.dec, frame="icrs")
    ahead = centre.directional_offset_by(float(posang) * u.deg, 10 * u.arcsec)
    x0, y0 = wcs.world_to_pixel(centre)
    x1, y1 = wcs.world_to_pixel(ahead)
    angle = np.degrees(np.arctan2(float(y1 - y0), float(x1 - x0)))
    return float((angle + 45.0) % 90.0 - 45.0)


def field_aligned_grid(image, wcs, logger=None, angle=None):
    """
    A grid for the pointing aligned with the footprint of `image` (the first
    dither, with WCS `wcs`), so that the field of view is not a rotated square
    inside a larger frame, whose NaN corners would be cropped away together
    with half of the field.

    The grid has the projection, tangent point and pixel scale of `wcs`,
    rotated by `angle` (the field orientation from the header, see
    `grid_angle_from_header`; if None, measured from the footprint,
    `footprint_angle`): CD' = CD R. Its
    centre pixel is at the same sky position as the centre of `image`, so the
    rotation centre of the alignments (the frame centre) stays at the same
    point on the sky, and it is large enough to hold the whole footprint. A
    proper rotation (no flip), so rotations measured on it are the same
    rotations on the sky as on the original grid.

    Returns
    -------
    target_wcs, shape, angle :
        The grid (or `wcs` itself), its shape (ny, nx) (or the shape of
        `image`), and the footprint angle in degrees (0 if the grid was not
        rotated).
    """
    source = "the header (DROT POSANG)"
    if angle is None:
        angle = footprint_angle(image)
        source = "the footprint of the first dither (no DROT POSANG in its header)"
        if logger:
            logger.warning(
                f"No DROT POSANG in the header of the first dither: field "
                f"orientation measured from its footprint ({angle:.2f} degrees)."
            )

    if not np.isfinite(angle) or abs(angle) <= GRID_ROTATION_MIN_ANGLE:
        return wcs, image.shape, 0.0

    phi = np.radians(angle)
    R = np.array([[np.cos(phi), -np.sin(phi)], [np.sin(phi), np.cos(phi)]])

    # old pixel p = c_old + R (p' - c_new): extent of the footprint in the
    # new frame, symmetric about the centre
    ny, nx = image.shape
    c_old = np.array([(nx - 1) / 2.0, (ny - 1) / 2.0])
    yy, xx = np.nonzero(np.isfinite(image))
    q = (np.column_stack([xx, yy]) - c_old) @ R  # = R^T (p - c_old) per row
    half = np.ceil(np.max(np.abs(q), axis=0)) + 1
    nx_new, ny_new = (2 * half + 1).astype(int)
    c_new = np.array([(nx_new - 1) / 2.0, (ny_new - 1) / 2.0])

    target_wcs = wcs.deepcopy()
    cd = wcs.pixel_scale_matrix @ R
    crpix_old = np.asarray(wcs.wcs.crpix, dtype=float) - 1.0  # 0-based
    crpix_new = c_new - R.T @ (c_old - crpix_old)

    # (the CD matrix replaces any PC / CDELT of the original: astropy ignores
    # CDELT once CD is set)
    if target_wcs.wcs.has_pc():
        del target_wcs.wcs.pc
    target_wcs.wcs.cd = cd
    target_wcs.wcs.crpix = crpix_new + 1.0
    target_wcs.wcs.set()

    if logger:
        logger.info(
            f"Field of view rotated by {angle:.2f} degrees on the grid of the "
            f"first dither (from {source}): the common grid of the pointing is "
            f"rotated to the field ({ny} x {nx} -> {ny_new} x {nx_new} px), so "
            f"its corners are not cropped away."
        )

    return target_wcs, (int(ny_new), int(nx_new)), float(angle)


def reproject_dithers(
    dither_set,
    wcs_set,
    logger=None,
    method="interpolation",
    header=None,
    return_angle=False,
    rotate_grid=False,
):
    """
    Reproject a stack of frames onto one common grid. Without `rotate_grid`
    (the default), the grid of the first frame as it is, with the minimum width
    and height of all frames as the shape. With `rotate_grid`, the grid of the
    first frame, rotated to its field of view if that is rotated by more than
    `GRID_ROTATION_MIN_ANGLE` (`field_aligned_grid`; the orientation from
    `header`, the primary header of the first frame, see
    `grid_angle_from_header`, or measured from the footprint without one).
    Otherwise (an unrotated field) the grid of the first frame is used as it
    is, with the minimum width and height of all frames as the shape.

    Returns (dither_set, wcs_set), and the grid rotation (degrees, 0 if not
    rotated) if `return_angle`; the reference is reprojected onto the same
    grid by the callers.
    """
    if logger:
        logger.info(
            f"Reprojecting dithered frames to the reference frame of the first frame using method '{method}'..."
        )

    if rotate_grid:
        target_wcs, shape, angle = field_aligned_grid(
            dither_set[0],
            wcs_set[0],
            logger=logger,
            angle=grid_angle_from_header(header, wcs_set[0], dither_set[0].shape),
        )
    else:
        target_wcs, angle = wcs_set[0], 0.0

    if angle == 0.0:
        # the grid of the first frame, as it is
        min_height = min([dither.shape[0] for dither in dither_set])
        min_width = min([dither.shape[1] for dither in dither_set])
        shape = (min_height, min_width)

    for i, dither in enumerate(dither_set):
        reprojected_dither, _ = reproject_image_to_target_wcs(
            dither,
            wcs_set[i],
            target_wcs,
            shape_out=shape,
            method=method,
        )

        dither_set[i] = reprojected_dither

        wcs_set[i] = target_wcs

    if logger:
        logger.info("Reprojection of dithered frames completed successfully.")

    if return_angle:
        return dither_set, wcs_set, angle
    return dither_set, wcs_set


class NorthUpDisplay:
    """
    Display transform for the QA plots of a pointing aligned on a rotated grid
    (`field_aligned_grid`): frames, points and vectors on the grid are shown
    in the orientation of the original frames (north up), on a canvas that
    holds the whole rotated grid. For display only: images are resampled
    bilinearly, nothing measured uses them. With `angle` 0 everything is
    returned unchanged.

    Parameters
    ----------
    shape : tuple
        Shape (ny, nx) of the frames on the grid.
    angle : float
        Rotation of the grid (degrees, as returned by `field_aligned_grid`).
    offset : tuple
        (x0, y0) added to all positions (`points`, `polygon`) before the
        transform: the position of pixel (0, 0) of a cropped frame in the
        frames of `shape`, so positions measured on the crop are shown on the
        whole (uncropped) frame. Default (0, 0).
    """

    def __init__(self, shape, angle=0.0, offset=(0.0, 0.0)):
        self.angle = float(angle or 0.0)
        self.shape = tuple(shape)
        self.offset = np.asarray(offset, dtype=float)
        ny, nx = self.shape
        self.c_in = np.array([(nx - 1) / 2.0, (ny - 1) / 2.0])
        phi = np.radians(self.angle)
        self.R = np.array([[np.cos(phi), -np.sin(phi)], [np.sin(phi), np.cos(phi)]])
        if self.identity:
            self.out_shape = self.shape
            self.c_out = self.c_in
        else:
            corners = np.array([[0, 0], [nx - 1, 0], [0, ny - 1], [nx - 1, ny - 1]], float)
            q = (corners - self.c_in) @ self.R.T
            half = np.ceil(np.max(np.abs(q), axis=0)) + 1
            nx_out, ny_out = (2 * half + 1).astype(int)
            self.out_shape = (int(ny_out), int(nx_out))
            self.c_out = np.array([(nx_out - 1) / 2.0, (ny_out - 1) / 2.0])

    @property
    def identity(self):
        """True if the grid is not rotated (nothing to transform)."""
        return abs(self.angle) < 1e-9

    def image(self, image):
        """The frame `image` (on the grid) north up; NaN outside the grid."""
        from scipy.ndimage import affine_transform

        if self.identity or image is None:
            return image
        image = np.ma.filled(np.asanyarray(image, dtype=float), np.nan)
        # output (display) pixel p_d -> grid pixel c_in + R^T (p_d - c_out);
        # affine_transform works in (row, col)
        Rt = self.R.T
        matrix = np.array([[Rt[1, 1], Rt[1, 0]], [Rt[0, 1], Rt[0, 0]]])
        c_out_rc, c_in_rc = self.c_out[::-1], self.c_in[::-1]
        offset = c_in_rc - matrix @ c_out_rc
        finite = np.isfinite(image)
        filled = np.where(finite, image, 0.0)
        shown = affine_transform(
            filled, matrix, offset=offset, output_shape=self.out_shape, order=1,
            mode="constant", cval=0.0,
        )
        cover = affine_transform(
            finite.astype(float), matrix, offset=offset, output_shape=self.out_shape,
            order=1, mode="constant", cval=0.0,
        )
        shown[cover < 0.5] = np.nan
        return shown

    def points(self, xy):
        """Grid positions (N, 2) (x, y) on the north-up display (`offset` added first)."""
        xy = np.asarray(xy, dtype=float) + self.offset
        if self.identity:
            return xy
        return self.c_out + (xy - self.c_in) @ self.R.T

    def vectors(self, v):
        """Vectors (N, 2) (dx, dy) on the grid, rotated to the north-up display."""
        v = np.asarray(v, dtype=float)
        if self.identity:
            return v
        return v @ self.R.T

    def polygon(self, x0, y0, x1, y1):
        """Corners (4, 2) of the grid rectangle [x0, x1] x [y0, y1] on the display."""
        corners = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)
        return self.points(corners)


def remove_nan_edges_dithers(dither_set, logger=None):
    """
    Estimates the NaN window for each dither, makes the most conservative window,
    applies to all dithers, and returns the cropped dither set and the cropping values
    to be used for the reference later on.
    """

    tops = []
    bottoms = []
    lefts = []
    rights = []

    if logger:
        logger.info("Estimating NaN windows for each dither...")

    for i, dither in enumerate(dither_set):
        all_edges, __ = estimate_nan_window(dither, logger=logger)

        top, bottom, left, right = all_edges

        tops.append(top)
        bottoms.append(bottom)
        lefts.append(left)
        rights.append(right)

    # find the max of all:

    top = np.max(tops)
    bottom = np.max(bottoms)
    left = np.max(lefts)
    right = np.max(rights)

    total_max = np.max(np.array([top, bottom, left, right]))

    if logger:
        logger.info(
            f"Cropping a total of {total_max} pixels from each edge to remove NaN edges from all dithers."
        )

    # crop all dithers to the same size
    for i, dither in enumerate(dither_set):
        dither_set[i] = dither[
            total_max : dither.shape[0] - total_max,
            total_max : dither.shape[1] - total_max,
        ]

    return dither_set, total_max


def transformation_matrix(tx, ty, rotation_deg, centre):
    """
    Convert the alignment result returned by AlignmentMethod.run()
    into a 3x3 homogeneous transformation matrix.

    The transformation is:

        p_target =
            centre + R(theta) @ (p_input - centre) + [tx, ty]

    for points p = [x, y] (x = column, y = row).

    Rotation convention (the same everywhere in the pipeline): rotation_deg is
    positive counter-clockwise as the frame is displayed with origin upper
    (the numpy array as read by astropy.io.fits), i.e. the convention of
    scipy.ndimage.rotate. In (x, y) with y = row this is a clockwise rotation,
    so theta = -rotation_deg.
    """

    theta = np.radians(-rotation_deg)

    cos_theta = np.cos(theta)
    sin_theta = np.sin(theta)

    R = np.array(
        [
            [cos_theta, -sin_theta],
            [sin_theta, cos_theta],
        ]
    )

    centre = np.asarray(centre, dtype=float)
    translation = np.array([tx, ty], dtype=float)

    # Convert the centre-based transformation into:
    #
    # p_target = R @ p_input + b
    #
    b = centre + translation - R @ centre

    T = np.eye(3)

    T[:2, :2] = R
    T[:2, 2] = b

    return T


def compose_transformations(T1, T2):
    """
    Compose two transformations.

    T1 maps:
        frame A -> frame B

    T2 maps:
        frame B -> frame C

    Returns:
        frame A -> frame C
    """

    return T2 @ T1


def inverse_transformation(T):
    """
    Return the inverse transformation.
    """

    return np.linalg.inv(T)


def matrix_to_parameters(T, centre):
    """
    Convert a 3x3 homogeneous transformation back to the
    (tx, ty, rotation_deg) convention used by AlignmentMethod.
    """

    R = T[:2, :2]
    b = T[:2, 2]

    # Recover theta from R.
    theta = np.arctan2(R[1, 0], R[0, 0])

    # same convention as transformation_matrix: theta = -rotation_deg
    rotation_deg = -np.degrees(theta)

    centre = np.asarray(centre, dtype=float)

    # b = centre + t - R @ centre
    #
    # therefore:
    #
    # t = b - centre + R @ centre
    translation = b - centre + R @ centre

    tx, ty = translation

    return tx, ty, rotation_deg


def _array_centre(shape):
    """Rotation centre (x, y) of an array of `shape` (ny, nx), as
    `pipeline._image_centre` (the centre scipy.ndimage.rotate rotates about)."""
    return ((shape[1] - 1) / 2.0, (shape[0] - 1) / 2.0)


def crop_parameters(tx, ty, rotation_deg, crop, full_shape, to_full=True):
    """
    Convert an alignment (tx, ty, rotation_deg: rotate about the frame centre,
    then shift) between a crop of a frame and the whole frame.

    The rotation is the same; the translation changes because the rotation
    centre moves: t_full = t_crop + (I - R)(c_crop - c_full), with c_crop the
    centre of the crop in full-frame pixels.

    Parameters
    ----------
    tx, ty, rotation_deg : float
        The alignment in the convention of the crop (`to_full` True) or of
        the whole frame (`to_full` False).
    crop : tuple
        (y0, y1, x0, x1): the crop is frame[y0:y1, x0:x1].
    full_shape : tuple
        Shape (ny, nx) of the whole frame.
    to_full : bool
        True: crop -> whole frame; False: whole frame -> crop.

    Returns
    -------
    tuple
        (tx, ty, rotation_deg) in the other convention.
    """
    y0, y1, x0, x1 = crop
    centre_crop = _array_centre((y1 - y0, x1 - x0))
    centre_full = _array_centre(full_shape)

    # crop pixel -> full frame pixel
    shift = np.eye(3)
    shift[:2, 2] = (x0, y0)

    if to_full:
        T = shift @ transformation_matrix(tx, ty, rotation_deg, centre_crop) @ np.linalg.inv(shift)
        return matrix_to_parameters(T, centre_full)

    T = np.linalg.inv(shift) @ transformation_matrix(tx, ty, rotation_deg, centre_full) @ shift
    return matrix_to_parameters(T, centre_crop)


def crop_translation_errors(tx_err, ty_err, rotation_err_deg, crop, full_shape):
    """
    Translation errors of an alignment measured on a crop, in the convention
    of the whole frame (`crop_parameters`): the rotation error moves the
    translation by (I - R)(c_crop - c_full), to first order by
    rotation_err (radians) x the offset of the crop centre (x offset in ty,
    y offset in tx), added in quadrature.
    """
    y0, y1, x0, x1 = crop
    centre_crop = np.add(_array_centre((y1 - y0, x1 - x0)), (x0, y0))
    dx, dy = centre_crop - np.asarray(_array_centre(full_shape))
    sigma = np.radians(rotation_err_deg)
    return (
        float(np.hypot(tx_err, dy * sigma)),
        float(np.hypot(ty_err, dx * sigma)),
    )


def detector_translation_to_sky_translation(wcs, dx, dy, logger=None):
    """
    Convert a detector/pixel translation (dx, dy) into
    RA/Dec coordinate offsets using the image WCS.

    Parameters
    ----------
    wcs : astropy.wcs.WCS
        WCS of the image.
    dx, dy : float
        Translation in pixels.

    Returns
    -------
    dRA : float
        RA offset in degrees.
    dDec : float
        Dec offset in degrees.
    """

    # WCS reference pixel, converted from FITS 1-based
    # coordinates to Astropy 0-based pixel coordinates.
    x0 = wcs.wcs.crpix[0] - 1
    y0 = wcs.wcs.crpix[1] - 1

    # Sky coordinate at reference position
    sky0 = wcs.pixel_to_world(x0, y0)

    # Sky coordinate after applying the detector translation
    sky1 = wcs.pixel_to_world(x0 + dx, y0 + dy)

    # RA difference, wrapped to [-180, +180] degrees
    dRA = (sky1.ra.deg - sky0.ra.deg + 180.0) % 360.0 - 180.0

    # Dec difference
    dDec = sky1.dec.deg - sky0.dec.deg

    if logger:
        logger.info(
            f"Converted detector translation (dx={dx}, dy={dy}) to sky offsets (dRA={dRA}, dDec={dDec})"
        )

    return dRA, dDec


def detector_errors_to_sky_errors(wcs, sigma_x, sigma_y, logger=None):
    """
    Convert 1-sigma errors of a detector/pixel translation (sigma_x, sigma_y)
    into 1-sigma errors of the RA/Dec offsets, in the same units as
    `detector_translation_to_sky_translation` (degrees of RA and Dec).

    Errors are not a displacement: pushing (sigma_x, sigma_y) through
    `detector_translation_to_sky_translation` gives a negative RA "error" when
    RA increases to the left (CD1_1 < 0), and lets the x and y errors cancel
    or add up when the WCS is rotated. Instead they are propagated through the
    local Jacobian J = d(RA, Dec) / d(x, y) of the WCS at the reference pixel
    (central differences of one pixel), assuming independent x and y errors:

        sigma_RA^2  = (dRA/dx  sigma_x)^2 + (dRA/dy  sigma_y)^2
        sigma_Dec^2 = (dDec/dx sigma_x)^2 + (dDec/dy sigma_y)^2

    Parameters
    ----------
    wcs : astropy.wcs.WCS
        WCS of the image (the same one used for the offsets).
    sigma_x, sigma_y : float
        1-sigma errors of the translation in pixels.

    Returns
    -------
    sigma_RA, sigma_Dec : float
        1-sigma errors of the RA and Dec offsets in degrees (always >= 0).
    """

    # WCS reference pixel, converted from FITS 1-based
    # coordinates to Astropy 0-based pixel coordinates.
    x0 = wcs.wcs.crpix[0] - 1
    y0 = wcs.wcs.crpix[1] - 1

    def sky(x, y):
        """Pixel (x, y) to (RA, Dec) in degrees."""
        ra, dec = wcs.pixel_to_world_values(x, y)
        return float(ra), float(dec)

    def difference(a, b):
        """Sky difference a - b in degrees, with the RA difference wrapped to [-180, 180]."""
        # RA difference wrapped to [-180, +180] degrees, Dec plain
        return (
            (a[0] - b[0] + 180.0) % 360.0 - 180.0,
            a[1] - b[1],
        )

    dRA_dx, dDec_dx = (v / 2.0 for v in difference(sky(x0 + 1, y0), sky(x0 - 1, y0)))
    dRA_dy, dDec_dy = (v / 2.0 for v in difference(sky(x0, y0 + 1), sky(x0, y0 - 1)))

    sigma_RA = float(np.hypot(dRA_dx * sigma_x, dRA_dy * sigma_y))
    sigma_Dec = float(np.hypot(dDec_dx * sigma_x, dDec_dy * sigma_y))

    if logger:
        logger.info(
            f"Converted detector errors (sigma_x={sigma_x}, sigma_y={sigma_y}) to "
            f"sky errors (sigma_RA={sigma_RA}, sigma_Dec={sigma_Dec})"
        )

    return sigma_RA, sigma_Dec


def sky_translation_to_detector_translation(wcs, dRA, dDec, logger=None):
    """
    Inverse of `detector_translation_to_sky_translation`: convert RA/Dec
    coordinate offsets back into a detector/pixel translation (dx, dy)
    using the image WCS.

    Parameters
    ----------
    wcs : astropy.wcs.WCS
        WCS of the image (the same one used for the forward conversion).
    dRA, dDec : float
        RA and Dec offsets in degrees.

    Returns
    -------
    dx, dy : float
        Translation in pixels.
    """

    # WCS reference pixel, converted from FITS 1-based
    # coordinates to Astropy 0-based pixel coordinates.
    x0 = wcs.wcs.crpix[0] - 1
    y0 = wcs.wcs.crpix[1] - 1

    # Sky coordinate at reference position (degrees)
    ra0, dec0 = wcs.pixel_to_world_values(x0, y0)

    # pixel position of the offset sky coordinate
    x1, y1 = wcs.world_to_pixel_values(ra0 + dRA, dec0 + dDec)

    dx = float(x1 - x0)
    dy = float(y1 - y0)

    if logger:
        logger.info(
            f"Converted sky offsets (dRA={dRA}, dDec={dDec}) to detector translation (dx={dx}, dy={dy})"
        )

    return dx, dy


# ----------------------------------------------------------------------------
# Output table convention (ESO MUSE pipeline OFFSET_LIST and pymusepipe)
# ----------------------------------------------------------------------------
#
# Internally an alignment is (tx, ty, rotation_deg): rotate the exposure about
# the centre of the common frame (`transformation_matrix`), then shift it by
# (tx, ty) pixels onto the reference. The output tables use the convention of
# the ESO MUSE pipeline and pymusepipe instead:
#
# - RA_OFFSET, DEC_OFFSET = RA, Dec (measured) - RA, Dec (reference) of the
#   pointing position of the exposure, in plain degrees (no cos(Dec)).
#   muse_exp_combine subtracts them from the RA / DEC of the exposure
#   (muse_xcombine.c); pymusepipe shifts CRPIX the same way.
# - ROTANGLE = -rotation_deg: pymusepipe adds it to HIERARCH ESO INS DROT
#   POSANG, which the MUSE pipeline uses with the opposite sign (SKY mode,
#   muse_astro_posangle) to rotate about the pointing position.
# - both rotate about the pointing position (the pixel of the exposure's own
#   CRVAL, = RA / DEC of the header), not about the centre of our frame, so
#   the translation is given for a rotation about that point.


def pointing_pixel(grid_wcs, exposure_wcs):
    """
    Pixel (x, y), 0-based, on the grid of `grid_wcs` of the pointing position
    of an exposure: the sky position of the reference pixel of its own WCS
    (CRVAL, the RA / DEC of the MUSE header). The ESO MUSE pipeline and
    pymusepipe rotate about this point.

    Parameters
    ----------
    grid_wcs : astropy.wcs.WCS
        WCS of the common frame the alignment is measured on.
    exposure_wcs : astropy.wcs.WCS
        Original WCS of the exposure (before the reprojection).

    Returns
    -------
    tuple
        (x, y) of the pointing position in pixels of `grid_wcs`.
    """

    ra, dec = exposure_wcs.celestial.wcs.crval
    x, y = grid_wcs.celestial.world_to_pixel_values(ra, dec)

    return float(x), float(y)


def alignment_to_table_offsets(wcs, tx, ty, rotation_deg, centre, pivot):
    """
    Convert an alignment (tx, ty, rotation_deg: rotate about `centre`, then
    shift, see `transformation_matrix`) into the output table convention
    (ESO MUSE pipeline and pymusepipe, see above).

    The same transformation is written as a rotation about the pointing
    position `pivot` (`pointing_pixel`), with the translation t' at that
    point. The offsets are the sky position the exposure gives the pointing
    position minus its true one (where it lands on the reference):
    world(pivot) - world(pivot + t').

    Parameters
    ----------
    wcs : astropy.wcs.WCS
        WCS of the common frame (in which `centre` and `pivot` are given).
    tx, ty, rotation_deg : float
        The alignment in the internal convention.
    centre : tuple
        (x, y) rotation centre of the internal convention.
    pivot : tuple
        (x, y) pointing position of the exposure.

    Returns
    -------
    tuple
        (RA_OFFSET, DEC_OFFSET, ROTANGLE), offsets in degrees of RA and Dec,
        ROTANGLE in degrees.
    """

    T = transformation_matrix(tx, ty, rotation_deg, centre)
    tx_pivot, ty_pivot, _ = matrix_to_parameters(T, pivot)

    ra0, dec0 = wcs.pixel_to_world_values(pivot[0], pivot[1])
    ra1, dec1 = wcs.pixel_to_world_values(pivot[0] + tx_pivot, pivot[1] + ty_pivot)

    # RA difference wrapped to [-180, +180] degrees, Dec plain
    ra_offset = (float(ra0) - float(ra1) + 180.0) % 360.0 - 180.0
    dec_offset = float(dec0) - float(dec1)

    return ra_offset, dec_offset, -float(rotation_deg)


def table_offsets_to_alignment(wcs, ra_offset, dec_offset, rotangle, centre, pivot):
    """
    Inverse of `alignment_to_table_offsets`: (RA_OFFSET, DEC_OFFSET, ROTANGLE)
    of the output table to (tx, ty, rotation_deg) of the internal convention
    (rotation about `centre`).

    Parameters
    ----------
    wcs : astropy.wcs.WCS
        WCS of the common frame (in which `centre` and `pivot` are given).
    ra_offset, dec_offset, rotangle : float
        Values of the output table (degrees).
    centre : tuple
        (x, y) rotation centre of the internal convention.
    pivot : tuple
        (x, y) pointing position of the exposure (`pointing_pixel`).

    Returns
    -------
    tuple
        (tx, ty, rotation_deg).
    """

    rotation_deg = -float(rotangle)

    ra0, dec0 = wcs.pixel_to_world_values(pivot[0], pivot[1])
    x1, y1 = wcs.world_to_pixel_values(ra0 - ra_offset, dec0 - dec_offset)

    T = transformation_matrix(
        float(x1) - pivot[0], float(y1) - pivot[1], rotation_deg, pivot
    )
    tx, ty, rotation_deg = matrix_to_parameters(T, centre)

    return float(tx), float(ty), float(rotation_deg)


def table_offset_errors(wcs, tx_err, ty_err, rotation_err_deg, centre, pivot):
    """
    1-sigma errors of RA_OFFSET and DEC_OFFSET (`alignment_to_table_offsets`)
    in degrees: the translation errors at the pointing position (the rotation
    error moves the translation by rotation_err (radians) x the distance of
    `pivot` from `centre`, added in quadrature, as `crop_translation_errors`),
    propagated with `detector_errors_to_sky_errors`.
    """

    dx, dy = np.subtract(pivot, centre)
    sigma = np.radians(rotation_err_deg)

    return detector_errors_to_sky_errors(
        wcs,
        float(np.hypot(tx_err, dy * sigma)),
        float(np.hypot(ty_err, dx * sigma)),
    )


def compare_distance(
    tx, ty, rot, con_tx, con_ty, con_rot, point_from_center=(100, 100)
):
    """
    For the point `point_from_center` in the input frame, compute the distance between the transformed point using (tx, ty, rot) and (con_tx, con_ty, con_rot).

    Rotates the point center, then translates it, and computes the distance between the two transformed points.
    """

    # Convert rotation from degrees to radians, same convention as
    # transformation_matrix (theta = -rotation)
    theta = np.radians(-rot)
    con_theta = np.radians(-con_rot)

    # Rotation matrices
    R = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])

    con_R = np.array(
        [
            [np.cos(con_theta), -np.sin(con_theta)],
            [np.sin(con_theta), np.cos(con_theta)],
        ]
    )

    # Transform the point using the first transformation
    transformed_point = R @ point_from_center + np.array([tx, ty])

    # Transform the point using the second transformation
    con_transformed_point = con_R @ point_from_center + np.array([con_tx, con_ty])

    # Compute the distance between the two transformed points
    distance = np.linalg.norm(transformed_point - con_transformed_point)

    return distance
