.. _output:

Output
======

Every run (and every method directory of a :ref:`hybrid run <hybrid>`) contains an
output table, dither tables, QA plots, a log and a run manifest, described below.

Example
-------

The output of the :ref:`worked example <worked_example>` (a hybrid run of one
pointing with 4 dithers), as shown by ``tree -L 2``:

.. code-block:: text

    $ tree -L 2 NGC1365_short_HYBRID
    NGC1365_short_HYBRID
    ├── aligment_log_2026-11-25_16-00-09.log
    ├── final_difference_images
    │   ├── difference_image_1_dither_1_final_FFT.webp
    │   ├── difference_image_1_dither_2_final_FFT.webp
    │   ├── difference_image_1_dither_3_final_FFT.webp
    │   ├── difference_image_1_dither_4_final_FFT.webp
    │   ├── difference_image_mosaic_Hybrid.webp
    │   └── mosaic_Hybrid.fits
    ├── Hybrid_alignment_output_table.fits
    ├── primary_FFT
    │   ├── aligment_log_2026-11-25_15-47-11.log
    │   ├── aligment_QA
    │   ├── FFT_alignment_output_table.fits
    │   ├── rotation_dither_table_1_FFT.csv
    │   ├── rotation_error_dither_table_1_FFT.csv
    │   ├── run_manifest.json
    │   ├── success_dither_table_1_FFT.csv
    │   ├── x_dither_table_1_FFT.csv
    │   ├── x_error_dither_table_1_FFT.csv
    │   ├── y_dither_table_1_FFT.csv
    │   └── y_error_dither_table_1_FFT.csv
    ├── secondary_OpticalFlow
    │   ├── aligment_log_2026-11-25_15-44-33.log
    │   ├── aligment_QA
    │   ├── OpticalFlow_alignment_output_table.fits
    │   ├── ...                         (same files as primary_FFT)
    └── tertiary_PointSources
        ├── aligment_log_2026-11-25_15-46-15.log
        ├── aligment_QA
        ├── PointSources_alignment_output_table.fits
        └── ...                         (same files as primary_FFT)

The QA plots of one alignment (here dither 2 to the reference) in the FFT
directory, as shown by ``tree -P`` (the ``dithers`` directory is empty: in
targeted dither mode no dither alignment was needed):

.. code-block:: text

    $ tree -P '*dither_2_to_reference*|*combined*' --prune NGC1365_short_HYBRID/primary_FFT
    NGC1365_short_HYBRID/primary_FFT
    └── aligment_QA
        ├── combined
        │   └── 1_combined_QA_FFT.webp
        └── science
            ├── angle_scan_model_1_dither_2_to_reference_FFT.webp
            ├── difference_image_1_dither_2_to_reference_FFT.webp
            ├── eps_vs_sigma_1_dither_2_to_reference.webp
            ├── translation_peak_1_dither_2_to_reference_FFT.webp
            └── translation_progression_1_dither_2_to_reference_FFT.webp

Every alignment is also run in the opposite direction
(``..._reference_to_dither_2_...``), and the result that is reported gets a
``difference_image_1_dither_2_final_FFT.webp``.

Output table
------------

``{method}_alignment_output_table.fits`` - one row per exposure, in the order of
the :ref:`configuration file <conf>`:

.. code-block:: text

    DATE_OBS, MJD_OBS, TPL_START, IEXPO_OBS, POINTING_OBS,
    RA_OFFSET, RA_OFFSET_ERROR, DEC_OFFSET, DEC_OFFSET_ERROR, ROTANGLE, ROTATION_ERROR,
    ALIGNMENT_QUALITY, ROUNDTRIP_DISTANCE

``RA_OFFSET``, ``DEC_OFFSET`` and ``ROTANGLE`` follow the convention of the ESO
MUSE pipeline and pymusepipe, see :ref:`offset convention <offset_convention>`.
The table header has ``OFFCONV = 'MUSE'`` to mark this; tables written before
this convention was introduced do not have the keyword (see below).
Offsets and their errors are in degrees of RA and Dec; the pixel errors are
propagated through the WCS Jacobian, so they are always positive and correct for any
position angle (but see :ref:`known limitations <known_limitations_errors>` on the
error estimates; the errors come from the difference between the forward and the
reverse alignment, see :ref:`consistency check <consistency_check>`). Failed and
inconsistent alignments have null values. ``ALIGNMENT_QUALITY`` is ``GOOD``,
``SUBOPTIMAL`` (round trip between ``--distance_threshold`` and
``--fail_threshold``: use with care, the QA plots carry a warning) or ``NONE`` (no
result); ``ROUNDTRIP_DISTANCE`` is the round trip in pixels (for a composed result
the largest round trip of the measurements it is built from). With
``--scale-ref`` there are two more columns, ``FLUX_SCALE`` and ``BACKGROUND`` (see
:ref:`reference flux scaling <scale_ref>`; NaN without a result; in the hybrid table
taken from the same method as the offsets).

.. _offset_convention:

Offset convention of the output table
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The output tables can be given to the ESO MUSE pipeline (``OFFSET_LIST`` of
``muse_exp_combine``) and to pymusepipe as they are:

* ``RA_OFFSET``, ``DEC_OFFSET`` (degrees) are the position the exposure gives its
  pointing position minus the true one: ``RA(measured) - RA(reference)``, plain
  degrees of RA (not multiplied by cos(Dec)). The MUSE pipeline *subtracts* them
  from the ``RA`` / ``DEC`` of the exposure; pymusepipe shifts the WCS the same way.
* ``ROTANGLE`` (degrees) is the angle pymusepipe adds to
  ``HIERARCH ESO INS DROT POSANG`` of the pixel tables.
* Both rotate about the pointing position of the exposure (the ``RA`` / ``DEC`` of
  its header, i.e. its ``CRVAL``), so the offsets are given for a rotation about
  that point, not about the centre of the frame.

The signs were derived from the source code of the MUSE pipeline (2.11.5) and
pymusepipe (``muse_xcombine.c``, ``muse_wcs.c``, ``align_pipe.py``); a test on
combined data is still to be done. The rotation sign assumes the derotator mode
``SKY`` (``HIERARCH ESO INS DROT MODE``), the usual mode; in ``STAT`` mode the MUSE
pipeline uses ``POSANG`` with the opposite sign.

.. note::
    Tables without ``OFFCONV = 'MUSE'`` were written before this convention was
    introduced: there, the offsets are to be *added* to ``CRVAL`` and ``ROTANGLE``
    is the rotation convention below, about the centre of the frame. The pipeline
    (initial guesses), the manual alignment tool and
    ``dev/replot_final_difference_images.py`` still read them correctly (with a
    warning).

.. _rotation_convention:

Rotation convention
^^^^^^^^^^^^^^^^^^^

Inside the pipeline (logs, QA plots) all alignments follow one convention:
degrees, positive counter-clockwise as the frame is displayed with origin upper,
i.e. as the numpy array is read by ``astropy.io.fits`` (the
``scipy.ndimage.rotate`` convention). An alignment is the correction to apply to
the input frame: rotate by the angle about the frame centre, then shift by the
translation (tx, ty) in pixels. Only the output table is converted to the
:ref:`offset convention <offset_convention>` above, where ``ROTANGLE`` has the
opposite sign; the log line "... -> RA_OFFSET = ..." of every exposure gives both.

.. note::
    In DS9 (origin lower) the same correction looks clockwise.

All dithers and the reference are reprojected onto a common grid per pointing,
so all alignments are measured on that pixel grid. Since every frame is
reprojected with its own WCS first, the measured values are the residual
corrections of the WCS, not the raw rotations.

.. _common_grid:

**The common grid.** By default, it is the WCS of the first dither as it is,
with the smallest width and height of all dithers. With ``--rotate_grid`` (off
by default), it is the WCS of the first dither (same pixel scale, same sky
position of the centre pixel), rotated so that the pixel axes run along the
edges of the field of view. The angle comes from the ``HIERARCH ESO INS DROT
POSANG`` keyword of the first dither (folded into [-45, 45) degrees, as a square
field looks the same every 90 degrees). Without the keyword, the angle is
measured from the outline of the valid pixels, with a warning. Below 1 degree the
grid is not rotated. The log reports the angle and its source ("Field of view
rotated by ..."). On a north-up grid, a field observed at e.g. 45 degrees would
lose most of its area when the common NaN edges are cropped (the crop is
symmetric); on the rotated grid only a thin border is cropped.

Consequences for the output with ``--rotate_grid``:

* ``x`` / ``y`` in the dither tables and the QA plots are pixel offsets on the
  rotated grid (not along RA / Dec). The final RA / Dec offsets are converted
  with the rotated WCS, so they are not affected. The rotation corrections do not
  depend on the grid orientation.
* All QA plots are shown **north up** (the frames as in the input cubes, with the
  markers and arrows rotated with them), so a rotated field looks tilted in the
  plots, with blank corners.

**Resampling.** All reprojections (dithers and reference) use 5th-order spline
interpolation (``reproject_interp`` with ``order=5``). NaN pixels are filled
before the interpolation (the spline would spread them) and pixels whose
interpolation touched them are set back to NaN. Of the methods offered by
``reproject``, this has the lowest resampling error: no measurable position bias
(below 0.002 px, against about 0.01 px for bilinear interpolation and about 0.1 px
for the flux-conserving adaptive method).

Dither tables
-------------

``{x,y,rotation}[_error]_dither_table_{pointing}_{method}.csv`` and
``success_dither_table_{pointing}_{method}.csv`` - the dither-to-dither tables
(``table[a, b]`` is the alignment of dither a -> dither b; for a pair measured in
both directions the mean of the two, with errors of half their difference, see
:ref:`consistency check <consistency_check>`). These are also what the
hybrid run reads for the initial guesses. See :ref:`dither alignment <dithers>`.

QA plot format
--------------

All QA plots are saved as WebP (lossy, quality 90): 3 - 5 times smaller than PNG,
with no visible difference. Browsers, image viewers on current systems and VS Code
open them.

.. _final_difference_images:

Final difference images
-----------------------

Every reported result gets a final difference image,
``aligment_QA/science/difference_image_{pointing}_dither_{i}_final_{method}.webp``,
always with the exposure shifted onto the reference by the final offsets (whether
they were measured forward, are the inverse of the reverse measurement, or were
composed via other dithers). These are the images copied to
``final_difference_images/`` in the hybrid run.

With ``--scale-ref`` (see :ref:`reference flux scaling <scale_ref>`) the reference is put on the flux scale of the exposure
(``reference / FLUX_SCALE - BACKGROUND``) and the difference is shown in MUSE
units, with a colour scale symmetric around 0, so a remaining flux or background
difference is visible; without it, both images are normalised to their maximum as
in the other QA plots. The difference images made during the measurements are kept
as they are.

.. _mosaic_qa:

Mosaic of the whole observation
-------------------------------

At the end of every run, all exposures with a result are combined into one
mosaic of the whole observation, twice: with their original WCS ("before") and
with their WCS corrected by the output table ("after"). Both are compared with
the reference in the same panels as the final difference images. A single method
run writes them to ``aligment_QA/science``, a hybrid run (for the hybrid table
only) to ``final_difference_images``:

* ``difference_image_mosaic_{method}.webp`` - the QA plot. The title gives the
  number of exposures used and left out, and the robust rms of the difference
  and the normalised cross-correlation (NCC) with the reference, before and
  after.
* ``mosaic_{method}.fits`` - extensions ``BEFORE`` and ``AFTER`` (the mosaics),
  ``REFERENCE`` (the reference on the mosaic grid, in its own unit) and
  ``NEXP_AFTER`` (number of exposures per pixel), for a closer look in e.g. DS9.

Details:

* The grid is north up (TAN, the MUSE pixel scale) and covers all exposures;
  the plot is shown north up, east left.
* The corrected WCS is made from the table alone, as the ESO MUSE pipeline applies
  it (``CRVAL - (RA_OFFSET, DEC_OFFSET)``, CD matrix rotated by ``ROTANGLE`` about
  ``CRPIX``, see :ref:`offset convention <offset_convention>`), so the "after"
  mosaic is what the MUSE pipeline and pymusepipe make of the table.
* Exposures without a result are left out of both mosaics (red dashed outlines).
  Overlapping exposures are averaged.
* With ``FLUX_SCALE`` / ``BACKGROUND`` in the table, every exposure is first put
  on a common flux scale. The reference is matched to the "after" mosaic with one
  fit of ``reference = FLUX_SCALE * (mosaic + BACKGROUND)`` and shown on the flux
  scale of the mosaic (the same for "before"); if the fit is not usable, both are
  normalised to their maximum.
* A failure only costs the plot, not the results.
  ``dev/plot_mosaic.py`` makes it for a finished run.

.. _qa_plots:

QA plots
--------

``aligment_QA/dithers``, ``aligment_QA/science`` and ``aligment_QA/combined`` - the
QA plots: difference images (also for failed, mirrored and composed alignments),
angle scans, FFT peak and progression plots, optical flow fields, point source
matches, and a one-page report per pointing. A failed alignment only gets its failed
difference image (``failed_aligment_*.webp``): the other QA plots of an alignment are
held back until it succeeds.

All image panels show the whole frame on the :ref:`common grid <common_grid>`
(north up if the grid is rotated), whatever part of it was aligned: the NaN edges
cut from all frames of a pointing and, with a bright star, the star-free rectangle
(see :ref:`methods <methods>`). If only a part was aligned, it is outlined in a
dashed lime line; outside of it the frames are shown, but they were not used in the
alignment.

Example QA plots are shown for every :ref:`method <methods>`, the
:ref:`angle scan <angle_scan>`, :ref:`composed alignments and the per-pointing report
<dithers>`, and in the :ref:`worked example <worked_example>`.

Log
---

``aligment_log_*.log`` - the log of the run. The last line gives the total execution
time (for the hybrid run, the top-level log gives the time of all three runs
together). A crashed or interrupted run ends with "ABORTED" and the traceback
instead of "finished" (also when a batch system stops the job with SIGTERM, e.g. at
the SLURM time limit). The log starts with the code version (git commit, and a
warning if the code has local changes), host, package versions, command line, the
pipeline settings and the method parameters; every alignment logs its duration,
every pointing its duration and the peak memory, and the run ends with a summary.

Unexpected errors do not end a run: an alignment that raises is logged with the
traceback and set as failed, a pointing that raises (e.g. an unreadable file) is
written as failed, and in the hybrid run a method that crashes only loses its own
results. Search the logs for "Unexpected error" and check the summary lines at the
end.

Run manifest
------------

``run_manifest.json`` - the reference file and input directory of the run. A run
into an output directory that holds the output of a different reference file is
refused (use a new output directory, or delete the manifest if the old output is not
needed); a different input directory with the same reference only gives a warning.
