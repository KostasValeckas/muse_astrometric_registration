.. _methods:

Alignment methods
=================

The pipeline supports several different alignment methods to cover different edge
cases in MUSE data. The methods all follow the same API. If you wish to implement
another method to support your case, see :ref:`implementing a new method
<new_method>` at the end of this page.

The method is chosen with ``--method`` in the :ref:`single method run <run>`, or with
``--primary`` / ``--secondary`` / ``--tertiary`` in the :ref:`hybrid run <hybrid>`.

.. _method_noalignment:

NoAlignment
-----------

Does nothing, for testing the plumbing (with the :ref:`angle scan <angle_scan>`
it only scans the rotation).

.. _method_pointsources:

PointSources
------------

Matches point sources with ``astroalign`` and fits a rotation + translation to the
matched pairs (least-squares errors; the reported errors are at least these, see
:ref:`errors <known_limitations_errors>`). astroalign only returns the sources of its
matched triangles (from at most its 50 brightest detections), so its transform is
used to re-match all sources detected in both frames (3 sigma, min. area 5 px,
unambiguous mutual nearest neighbours within 3 px); the astroalign matches are kept
if that finds fewer. Before the matching, bright stars are smoothed down to the
background in both frames (see :ref:`bright stars <bright_star_filter>`); the
detection threshold is relative to each frame, so it does not depend on the unit of
the reference.

Every alignment gets a QA plot ``point_sources_*.webp``: the numbered matched
sources in both frames (accepted / rejected), the measured displacements, the fit
residuals in the frame and in the (dx, dy) plane with the threshold, and a
histogram of the residual lengths against the expected Rayleigh distribution.

.. figure:: pictures/worked_example_point_sources.png
    :width: 100%
    :alt: PointSources QA plot

    ``point_sources_*.webp`` for dither 2 to the reference of the :ref:`worked
    example <worked_example>`. 18 sources were matched, 16 accepted and 2 rejected
    (red) by the 0.84 px threshold. **Top:** the matched sources in the reference
    and the input, and the measured displacements (~7 px to the left). **Bottom:**
    the fit residuals in the frame (rms 0.37 px), as vectors with the threshold
    (dashed) and 1 sigma (dotted) circles, and the histogram of the residual
    lengths with the expected Rayleigh distribution.

Outliers are rejected with an adaptive threshold (see :ref:`outliers`), limits
[0.1, 1.5] px. Matched centroids on real MUSE data scatter by 0.2-0.8 px per axis
and mismatches are off by 1.5-5 px. The first fit uses a robust (soft-L1) loss, so
mismatches do not set the first threshold. An alignment needs at least 5 accepted
sources to count as a regular result; if astroalign finds fewer matches, its settings
are loosened step by step. If no setting reaches 5, the attempt with the most matches
is still used, down to 3 sources, if re-matching all detected sources with the
astroalign transform confirms them (a spurious triangle re-matches no sources).

With fewer than 3 confirmed matches, astroalign (which needs a triangle) is not
trusted, and a **simple matching fallback** is tried. It is conservative on purpose,
so it fails rather than matching noise:

* only clear sources are used: 5 sigma, at least 10 px area, at most the 10 brightest
  per frame;
* every input / reference pair with an offset within 10 px of the initial guess (or
  of 0 without one) is a candidate offset. The offset shared by the most pairs (within
  1.5 px) wins, and it must be unique: no other offset (more than 6 px away) may have
  as many pairs. A single pair is therefore only accepted if no other pair lies
  within the 10 px search radius;
* at that offset, unambiguous mutual nearest neighbours within 1.5 px are matched.

A result from these few sources (fewer than 5, from astroalign or from the fallback)
is always **sub-optimal**: the rotation is not estimated at all (fixed at 0, whatever
the run settings; the frames are already reprojected with their WCS), only the
translation is fitted to the sources, and with fewer than 3 sources its errors are at
least 0.5 px (the scatter the 1.5 px outlier limit allows). The forward / reverse
round trip cannot check such a result (both directions use the same few sources), so
the pipeline marks it sub-optimal and keeps at least the method's own errors. A real
rotation left in the WCS is absorbed by the translation (a source 100 px from the
frame centre moves by ~0.9 px per 0.5 degrees), and the reported rotation error is 0.

.. _method_opticalflow:

OpticalFlow
-----------

``spacepylot`` computes the dense TV-L1 flow field between the frames, and the rigid
transform is fitted to a grid of flow vectors in this repository (not with
``spacepylot``'s own homography step, which refers the translation to the corner of
its cropped frame and whose translation-only fit is broken with ``skimage`` >= 0.26).
Errors come from a spatial block bootstrap of the flow vectors (5x5 tiles). If the
inliers lie in too few tiles for the bootstrap, a conservative fallback is used
(residual scatter of the flow vectors over sqrt(number of tiles)), never 0.

Every alignment gets a flow field QA plot ``flow_field_*.webp``: the measured flow,
the fitted rigid model, the residual flow and the residual vectors.

.. figure:: pictures/methods_flow_field.png
    :width: 100%
    :alt: OpticalFlow QA plot

    ``flow_field_*.webp`` for dither 2 to the reference of the :ref:`worked example
    <worked_example>`. **Top left:** the measured flow vectors, with the outliers
    in red (2597 of 3249 vectors are inliers). **Top right:** the fitted rigid model
    on the same arrow scale (~7 px shift). **Bottom:** the residual flow of the
    inliers (rms 0.53 px) and the residual vectors with the inlier threshold
    (1.0 px: 3 sigma = 1.14 px, clipped to the upper limit). The title gives the
    result and the control-shift check (recovered within 0.013 px, tolerance
    1 px).

Because TV-L1 can fail silently (flow frozen at zero, which is perfectly smooth and
passes the forward/reverse consistency check):

* The filtered frames are scaled to unit standard deviation before TV-L1. Without
  this the flow of smooth fields stays at zero (a 3.6 px shift came out as 0.02 px).
* Control-shift check: the input aligned with the result is shifted by a known
  (1.7, -2.3) px, and the flow must recover that shift within ``--fail_threshold``
  (default 1 px). If not, the alignment is set as failed (only
  ``failed_aligment_*.webp``); the log states the recovered error. This is a sanity
  check, not a precision requirement: a flow that does not follow the image (e.g.
  frozen at zero) misses the control shift by its whole size (2.9 px), while the
  precision is graded by the forward / reverse :ref:`round trip
  <consistency_check>`. (A tighter tolerance of 0.3 px rejected alignments that
  were fine: on images that differ a lot, e.g. MUSE against a blurrier reference,
  the flow under-measures the small control shift by ~0.5 px while it measures the
  large real offset correctly.)

Outliers are rejected with an adaptive threshold (see :ref:`outliers`), limits
[0.05, 1.0] px (``residual_threshold_min``, ``residual_threshold_max``). The first,
rough step (RANSAC) keeps a fixed 0.5 px (``residual_threshold``). The upper limit
used to be 0.5 px, tuned on synthetic frames where the TV-L1 residuals scatter by
~0.07 px per axis; on real MUSE data the core of the residuals scatters by
~0.35-0.4 px, so 0.5 px cut at ~1.4 sigma and kept only ~25% of the vectors (see
:ref:`known limitations <known_limitations>`).

.. _method_fft:

FFT
---

Phase correlation on band-passed (difference of Gaussians) frames, over a range of
filter scales (sigmas), with a known control offset as a self-check. A translation
is accepted when several consecutive sigmas agree, the control offset is recovered
(``control_tol``, 0.05 px), and the peak has a similar shape to the control peak
(elliptical Gaussian fits, shown in the ``translation_peak_*.webp`` QA plots) and at
least 80% of the SNR of the weaker of the two self-matches (``snr_ratio_min``): the
control peak of the input, and the same control (the frame against a shifted copy of
itself) on the reference, compared per sigma. Between 80% and 90%
(``snr_ratio_good``) the translation is accepted, but the alignment is marked
**sub-optimal**; the search prefers a run of sigmas that reaches 90% and only falls
back to a weaker one if there is none (with the angle scan, the result is sub-optimal
if most fine-scan translations needed the weaker ratio). A real match is limited by
the worse of the two
frames (e.g. the blurrier one), so this test is the same in both directions; with
only the control peak of the input as the yardstick, a sharp MUSE frame against a
blurrier reference could fail in one direction only. With an initial guess, the peak
is only searched within +/- 1 px of it.

The direct rotation estimate compares the band-passed frames in polar Fourier
coordinates, where a rotation becomes a shift in angle, for every sigma, against a
known control rotation. The rotation of the sigma with the highest peak SNR among
those that recover the control rotation is used. With the :ref:`angle scan
<angle_scan>` (the default for the primary method of the hybrid run), this
estimate is only the first check before the scan.

FFT makes three method-specific QA plots per alignment (and the
``angle_scan_model_*.webp`` plot of the angle scan):

.. figure:: pictures/methods_fft_translation_peak.png
    :width: 100%
    :alt: FFT translation peak QA plot

    ``translation_peak_*.webp`` for dither 2 to the reference of the :ref:`worked
    example <worked_example>`. **Left:** the main and the control correlation
    peaks with the expected, integer and refined peak positions and the fitted
    FWHM. **Middle:** x and y cuts through the main peak. **Right:** the fitted
    peak shapes of the main and control peaks; the SNR ratio to the weaker of the
    two self-matches (0.94, min. 0.80, good from 0.90) and the shape deviation (0.08, max. 0.50)
    both pass.

.. figure:: pictures/methods_fft_translation_progression.png
    :width: 70%
    :align: center
    :alt: FFT translation progression QA plot

    ``translation_progression_*.webp``: the translation estimate at every sigma
    (accepted / rejected), the group of consecutive sigmas that agree within the
    tolerance (circled), and the final estimate with the error of the mean.

.. figure:: pictures/methods_fft_eps_vs_sigma.png
    :width: 60%
    :align: center
    :alt: FFT direct rotation estimate per sigma

    ``eps_vs_sigma_*.webp``: the direct rotation estimate (eps, the rotation is
    -eps) at every sigma, and the sigma that was used (dashed). Here the estimate
    varies between -0.30 and -0.47 degrees with sigma, which is why the direct
    rotation fits are not precise to sub-degree level, see :ref:`known limitations
    <known_limitations>`.

.. _bright_star_filter:

Bright stars
------------

Bright foreground stars can dominate the alignment: ``FFT`` correlates the pixel
values directly, and a saturated star in the reference has a flat top and a halo
of a different size than the same star in a MUSE frame. ``OpticalFlow`` equalises
the histogram of both frames, so the brightness of a star does not dominate, but
the different shapes still give wrong flow vectors around it. Bright stars are
therefore always handled (there is no option to turn this off):

* ``FFT`` and ``OpticalFlow``, all alignments (exposure vs reference and dither vs
  dither): only the **largest star-free rectangle** of the frames is aligned, and the result is
  converted back to the whole frame, so the rotation is, as always, about the centre
  of the frame (the translation changes by (I - R)(c_crop - c_frame) when the
  rotation centre moves; the rotation error is added to the translation errors over
  the offset of the crop centre). The initial guesses are converted to the crop the
  same way. If the rectangle covers less than 40 % of the valid area of the frames,
  or is less than 100 px on a side, the stars are smoothed away on the whole frame
  instead (see below). This includes the dither alignments: even a star that looks
  the same in both frames can dominate them (on a synthetic dither pair, one bright
  star made ``OpticalFlow`` miss a 0.4 degree rotation completely).
* ``PointSources``, all alignments: the stars are **smoothed down to the
  background** (this replaces the earlier 15 px block mask).
* Frames without bright stars are not changed at all.

The stars are found the same way for all methods:

#. **Candidates:** connected regions above 50 robust standard deviations above the
   median of the frame, one per region at its brightest pixel.
#. **Fit:** an elliptical Moffat profile on a tilted plane, out to where a first
   guess of the profile falls to 5 noise sigmas (so the galaxy light around a
   compact star does not pull the fit). A saturated source (a flat top) is fitted
   without the flat top, and its amplitude is at least the height of the flat top,
   so the profile comes from the shoulders and the wings.
#. **Star-like or not:** only sources with a fitted FWHM of at most 10 px (2
   arcsec), an axis ratio of at least 0.6, a fit residual of at most 0.5 and a
   Moffat power above 1.6 count as stars. Galaxy nuclei and bright HII regions are
   kept: fitted out to where they dominate, a nucleus looks like a core with very
   heavy wings (its bulge), at the lower bound of the Moffat power (1.5), while
   stars on MUSE frames typically have 1.7 - 3.4. The FWHM of a saturated source is not
   constrained by the fit, so for those the decision rests on the other criteria.
#. **Both frames:** a source that is star-like in either frame is handled in both
   (its counterpart within 15 px, or a fit at the same position if it is below the
   threshold there), over the same area, so the frames keep the same structure.
#. **Radius:** where the fitted profile falls to 1 noise sigma of the frame (the
   small-scale noise: the frame minus its smoothed copy), at most 60 px; for a star
   in both frames the larger of the two.
#. **Smoothing (PointSources, and the fallback):** inside the radius, a smooth
   estimate of the surroundings (a normalised gaussian convolution of the frame
   without the stars, sigma = half the radius), blended in with a cosine taper, so
   the galaxy light continues smoothly through the star and no edge is left for the
   band-pass filters. Structure under the star is lost.

Only the frames the methods align are changed: the flux normalisation and the final
difference images use the original frames. Like all QA plots (see :ref:`QA plots
<qa_plots>`), the plots that the methods save during an alignment show the whole
frame of the common grid, with the aligned area outlined. Every alignment with
a star gets a QA plot ``bright_stars_*.webp`` (also when the alignment fails): for
both frames the frame with the stars (circles: radius), the kept candidates
(crosses) and the star-free rectangle (green; dashed if it was too small), the
aligned area alone (crop) or the smoothed frame, the removed light, and the radial
profiles of the stars: the data as the median per 1 px radius bin (markers, with the
16 - 84 % spread as a band; grey squares: saturated core, not fitted), the fitted
profile as a white line with a halo in the star colour, the removal radius (dashed)
and the noise level it is set from (dotted). The log has one line per candidate
("Bright star filter (...): source at ...") and the rectangle that was used
("Bright stars in ...: aligning the largest star-free rectangle ...").

A smaller aligned area also means fewer features: in sparse fields the bright stars
can be most of what the frames share.

.. _outliers:

Outlier rejection
-----------------

Both ``PointSources`` and ``OpticalFlow`` reject outliers iteratively with an
adaptive threshold on the length of the residual vector: 3 robust sigmas of the
residual scatter (sigma = median residual length / 1.1774, the Rayleigh median, so
robust to up to 50% outliers), clipped to a lower and upper limit. Residuals of all
points are recomputed in every pass, so a rejected point can come back.

.. _new_method:

Implementing a new method
-------------------------

Every method is a subclass of ``AligmentMethod`` in ``muse_astrometric_registration/methods.py``. The
pipeline only calls its ``run()`` method, so all the logic around it (reprojection,
round-trip and :ref:`dither checks, composition <dithers>`, :ref:`output tables
<output>`, QA summaries) is reused
for free. ``NoAlignment`` is the smallest working example. The steps are:

#. **Subclass** ``AligmentMethod``. The pipeline creates the method as
   ``Method(QA_path=..., logger=...)``, so the constructor must accept these two
   keywords and give defaults to all other parameters. Pass a name and a version
   to the base class:

   .. code-block:: python

       class MyMethod(AligmentMethod):

           def __init__(self, logger=None, QA_path=None, my_parameter=1.0):
               super().__init__("MyMethod", "0.1.0", logger=logger, QA_path=QA_path)
               self.my_parameter = my_parameter

#. **Implement** ``run()`` with the same signature as the base class
   (``reference_frame, input_frame, obs_name, reference_wcs=None, input_wcs=None,
   initial_guess_translation=(None, None), initial_guess_rotation=None,
   save_QA=True, show_QA=False, skip_rotation_estimation=False,
   scan_for_angles=False, **kwargs``). It returns

   .. code-block:: python

       return (tx, ty), rotation, (tx_error, ty_error), rotation_error, success

   or ``self.FAILED_RETURN`` on failure. ``tx, ty`` are the correction of the
   input in pixels and ``rotation`` the rotation in degrees to apply to the input
   about the frame centre, before the translation, following the
   :ref:`rotation convention <rotation_convention>`.

#. **Respect the flags.** The initial guesses can be ``None`` (no guess). With
   ``skip_rotation_estimation`` the rotation is fixed at 0. With
   ``scan_for_angles``, use the shared :ref:`angle scan <angle_scan>` instead of
   your own rotation estimator: write a function that returns the scan metric
   for a trial angle (``self._scan_difference_metric`` with your translation-only
   estimate) and pass it to ``self._scan_for_best_angle``, with your
   translation-only estimate at 0 degrees as ``expected_shift``. ``OpticalFlow``
   is a compact example.

#. **QA plots.** Call ``self.plot_difference_image`` for a successful alignment
   and ``self.plot_failed_aligment`` for a failed one. Save your own plots with
   ``self._save_QA_figure(f"{self.QA_path}/my_plot_{obs_name}.{QA_EXTENSION}")``: plots made
   during ``run()`` are only written if the alignment succeeds. An unexpected
   error in ``run()`` is logged with its traceback and the alignment is set as
   failed, so a long run does not stop.

#. **Register the method** under its name in the ``switcher`` dictionaries of
   ``run.py`` and ``hybrid_pipeline.py`` (and in their help texts), so it
   can be chosen with ``--method`` / ``--primary`` etc.

Test it with the :ref:`worked example <worked_example>`, first with the
:ref:`single method run <run>`.
