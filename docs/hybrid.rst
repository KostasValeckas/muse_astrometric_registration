.. _hybrid:

Hybrid run
==========

The pipeline is designed to support several different :ref:`alignment methods <methods>`
to cover different edge cases in MUSE data. To make sure all of them are
exhausted, the pipeline can be run in hybrid mode, where all of the methods
are deployed and support each other with initial guesses and statistics.
The pipeline automatically produces one best-attempt registration per frame,
but also all the individual per-method alignments.

The hybrid pipeline is configured to run with three methods at once with all 
having a specific priority role in estiamting the final results, and what methods 
are used for what priority can be chosen by the user.

Quickstart
----------

.. code-block:: bash

    muse_astrometric_registration_hybrid NGC1365.json ../reference/NGC1365_reference.fits \
        --input_dir ../MUSE/ --output_dir NGC1365_HYBRID --plot_headless

How the methods are combined
----------------------------

#. The secondary (default :ref:`OpticalFlow <method_opticalflow>`) and tertiary
   (default :ref:`PointSources <method_pointsources>`)
   methods run first, as isolated runs of the pipeline, without initial guesses and
   with their direct rotation estimators.
#. The primary method (default :ref:`FFT <method_fft>`) runs with initial guesses read from the
   results on disk: from the secondary method if it has a result, else from the
   tertiary, else without a guess. The :ref:`angle scan <angle_scan>` is on by
   default for the primary.
#. The final table takes, for every exposure, the first good result in the order
   primary, secondary, tertiary; if no method has a good result, the first
   sub-optimal one (see :ref:`consistency check <consistency_check>`); else null.
   It adds a column ``ALIGNMENT_METHOD`` with the method that was used (the
   ``ALIGNMENT_QUALITY`` and ``ROUNDTRIP_DISTANCE`` come from the same method).
#. The :ref:`final difference images <final_difference_images>` of exactly the
   results in the final table are copied to ``final_difference_images/``.

Flags
-----

.. code-block:: text

      --primary PRIMARY     Primary method. Default is FFT.
      --secondary SECONDARY
                            Secondary method (first source of initial guesses).
                            Default is OpticalFlow.
      --tertiary TERTIARY   Tertiary method (second source of initial guesses).
                            Default is PointSources.
                            (Options for all three: NoAlignment, PointSources, FFT,
                            OpticalFlow.)
      --plot_headless       Generate plots without a GUI.
      --distance_threshold DISTANCE_THRESHOLD
                            Round-trip distance (pixels) up to which a forward /
                            reverse pair is good. Default is 0.10.
      --fail_threshold FAIL_THRESHOLD
                            Round-trip distance (pixels) above which an alignment
                            fails; in between it is written but marked SUBOPTIMAL.
                            Also the tolerance of the OpticalFlow control-shift
                            check. Default is 1.0.
      --rotate_grid         Align on the grid of the first exposure rotated along the
                            field of view, for all methods (see the common grid
                            section of the output page). Default: the grid as it is.
      --skip_rotation_estimation
                            Fix the rotation at zero for all methods.
      --no_primary_angle_scan
                            The primary method uses its direct rotation estimator
                            instead of the angle scan.
      --secondary_angle_scan
                            The secondary method uses the angle scan.
      --tertiary_angle_scan
                            The tertiary method uses the angle scan.
      --primary_dither_mode {full,targeted}
                            Default is 'targeted' (the primary is the slow method).
      --secondary_dither_mode {full,targeted}
                            Default is 'full'.
      --tertiary_dither_mode {full,targeted}
                            Default is 'full'.
      --scale-ref           See the flux scaling page.
      --ref_filter REF_FILTER
                            Default is WFI_BB.
      --ref_unit REF_UNIT   Unit of the reference (e.g. uJy), used instead of its BUNIT.
      --n_cores N_CORES     Number of CPU cores to use: independent alignments run at
                            the same time in this many worker processes, one core each.
                            Default is 1.

See :ref:`alignment methods <methods>` (and how :ref:`bright stars <bright_star_filter>`
are handled), :ref:`angle scan <angle_scan>`,
:ref:`dither alignment <dithers>` (dither modes, ``--distance_threshold``,
``--fail_threshold``), :ref:`common grid <common_grid>` (``--rotate_grid``) and
:ref:`reference flux scaling <scale_ref>` (``--scale-ref``, ``--ref_filter``,
``--ref_unit``).

.. _n_cores:

**Cores.** ``--n_cores N`` runs up to N alignments at the same time, in worker
processes: the science alignments of a pointing (both directions of every dither)
and the pairs of a full dither table. The steps in between (round-trip checks,
recovery, targeted dither links, QA reports, flux normalisation) and the methods of
a hybrid run still run one after the other, so a pointing with many dithers profits
most. Every process uses one core: numpy and scipy are always limited to one thread
(their multi-threading is slower than one thread for these image sizes; the log
lists the thread pools at the start, "Thread pools: ..."). The results do not
depend on ``--n_cores``. The workers write their QA plots and log lines
themselves, so the log lines of alignments that run at the same time are
interleaved; every line names its alignment. On a cluster, set it to the number of
cores the job was given (e.g. ``--n_cores $SLURM_CPUS_PER_TASK`` with SLURM), and
see the memory: every worker holds the frames of the pointing.

Output directory
----------------

.. code-block:: text

    NGC1365_HYBRID/
        secondary_OpticalFlow/          full output of the secondary run
        tertiary_PointSources/          full output of the tertiary run
        primary_FFT/                    full output of the primary run
        final_difference_images/        difference images of the reported results
        Hybrid_alignment_output_table.fits
        aligment_log_*.log

See :ref:`output <output>` for the contents of every method directory.
