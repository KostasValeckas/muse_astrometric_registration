.. _known_limitations:

Known limitations
=================

The software is in open beta. These are the limitations we know of so far.

.. _known_limitations_errors:

Error estimation
----------------

All error estimation in the pipeline has been implemented with simplifying assumptions, 
and not tested properly on large scale datasets for correctness. Do not use 
these error estimations for scientific analysis.

The reported errors come from the difference between the forward and the reverse
alignment (half their difference, see :ref:`consistency check <consistency_check>`).
That is only two estimates per alignment, so the error itself is very uncertain: two
directions that agree by chance give a tiny error. It also misses every error the
two directions share (the same wrong angle in both, the same feature mismatched,
the scan pulled the same way). On the :ref:`worked example <worked_example>` these
errors are 5 - 10 times smaller than the bootstrap errors of ``OpticalFlow``.

For ``PointSources``, the two directions fit the same matched sources, so they
agree almost exactly by construction. Its errors are therefore the larger of the
round-trip errors and its own least-squares errors (as for every result a method
marks as sub-optimal itself).

Rotation angles
---------------

* **The direct angle fits do not agree to high sub-degree precision.** The rotation
  estimators of the individual methods (:ref:`FFT <method_fft>`,
  :ref:`OpticalFlow <method_opticalflow>`, :ref:`PointSources <method_pointsources>`,
  without the :ref:`angle scan <angle_scan>`) can give rotations that differ by ~0.1 degrees
  for the same exposure, much more than their reported errors. In the
  :ref:`worked example <worked_example>`, the rotations of the same dither differ
  by up to ~0.14 degrees between the methods.

* **The angle scan is the most stable approach so far, but not infallible.** For
  this reason it is on by default for the primary method of the
  :ref:`hybrid run <hybrid>`. Check the angle scan QA plots (``angle_scan_model_*.webp``) and
  the :ref:`final difference images <final_difference_images>`, especially for exposures with few features or
  strong artifacts.

* **Compare the scan angle with the direct fit.** The scan fits the flux scale of
  the input to the reference at every angle (see :ref:`angle scan <angle_scan>`):
  without it, a scaled copy of the galaxy stays in the difference even at the
  correct alignment, and the scan can be pulled to an angle 0.2-0.9 degrees off
  (it reaches the wrong alignment by rotating, since the FFT translation changes
  with the trial angle when the bright structure is off the frame centre). Compare
  the angle of the scan with the direct fit in the log ("Direct FFT fit for ...
  succeeded (rotation ... degrees)") and with the other methods. An error shared by
  both directions is not always caught by the forward / reverse consistency check.

* **The reported angle error of the scan is too small.** It only covers the
  scatter of the scan points around the fit. The noise in the images is the same
  at every scanned angle, so it shifts the whole curve, and this is not included
  yet: on synthetic frames the minimum moves by ~0.01 degrees between noise
  realisations, much more than the reported error. In the worked example, storing
  the reference as float32 instead of float64 alone moved the FFT angle by
  ~0.001 degrees, several times its reported error.

Optical flow outlier rejection
------------------------------

* **The OpticalFlow outlier threshold is a compromise.** The adaptive
  :ref:`outlier threshold <outliers>` is 3 robust sigmas of the residuals, clipped
  to an upper limit of 1.0 px (``residual_threshold_max``). On real MUSE frames the
  kept flow vectors have a core scatter of ~0.35 px per axis, with a real tail of
  bad vectors that the threshold should remove; on synthetic frames the TV-L1
  residuals scatter by only ~0.07 px. A lower limit (e.g. 0.5 px) keeps only a
  small fraction of the vectors on real data, a higher one lets more of the tail
  in.

.. _known_limitations_units:

Reference units (``--scale-ref``)
---------------------------------

* **Wrong units in the reference header.** Some WFI references
  (``*_Rc_flux_nosky.fits``) have ``BUNIT = 'mJy'`` while their data are in
  microJansky (the same header says ``ZUNIT = 'micro Jansky'``): they give
  FLUX_SCALE ~ 1000. A wrong unit makes FLUX_SCALE off by the same factor
  (BACKGROUND, in the unit of the exposure, is not). The alignment itself is not
  affected: all methods are insensitive to a constant factor (the bright-source
  filter of ``PointSources`` is relative to each frame).

  To catch this, FLUX_SCALE is first fitted for every pointing before any alignment
  (dither 1, as reprojected with its WCS):

  #. With the unit of the header (or ``--ref_unit``): used if FLUX_SCALE is within
     a factor 10 of 1.
  #. If not, the known WFI case is fixed: only if the unit came from ``BUNIT``,
     ``BUNIT`` is mJy and ``ZUNIT`` is microJansky, the reference is converted as
     microJansky, and used if FLUX_SCALE is then within a factor 10 of 1 (warning
     in the log). This is decided at the first pointing and used for the whole run.
  #. Otherwise everything about the conversion is logged as an error and the run
     stops (the hybrid run as a whole): it does not run with a wrong unit.

  A run whose median FLUX_SCALE after the alignment is more than a factor 10 from 1
  ends with a warning in the log. If the ``BUNIT`` is wrong in another way, set the
  unit with ``--ref_unit``.

* **Unit strings are read literally.** ``BUNIT = 'A'`` is Ampere, not Angstrom
  (``Angstrom``), so it cannot be converted and stops the run, as do counts and
  surface brightness units. Use ``--ref_unit`` to override it.
