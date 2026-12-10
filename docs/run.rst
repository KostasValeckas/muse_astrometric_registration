.. _run:

Single method run
=================

This mode uses the pipeline structure to perform the registration with one
:ref:`alignment method <methods>` only. It is meant as a supplement to the
:ref:`hybrid run <hybrid>`, for when only one method is wanted, for scientific or
debugging reasons.

Quickstart
----------

.. code-block:: bash

    muse_astrometric_registration_single configuration_file reference_file --input_dir path_to_directory_with_data \
        --output_dir path_to_directory_where_QA_plots_and_results_will_be_stored

For example:

.. code-block:: bash

    muse_astrometric_registration_single NGC0253.json NGC0253_Rc_flux_wcomb.fits --input_dir /NGC0253/MUSE/ \
        --output_dir NGC0253_TEST --method FFT

Flags
-----

.. code-block:: text

      --method METHOD       NoAlignment (default), PointSources, OpticalFlow, FFT, or All
                            (runs PointSources, OpticalFlow and FFT one after the other,
                            mostly for testing).
      --plot_headless       Generate plots without a GUI (use this on servers).
      --distance_threshold DISTANCE_THRESHOLD
                            Round-trip distance (pixels) up to which a forward /
                            reverse pair is good. Default is 0.10.
      --fail_threshold FAIL_THRESHOLD
                            Round-trip distance (pixels) above which an alignment
                            fails; in between it is written but marked SUBOPTIMAL.
                            Also the tolerance of the OpticalFlow control-shift
                            check. Default is 1.0.
      --rotate_grid         Align on the grid of the first exposure rotated along the
                            field of view (see the common grid section of the output
                            page). Default: the grid as it is.
      --skip_rotation_estimation
                            Fix the rotation at zero, only the translation is fitted.
      --scan_for_angles     Estimate the rotation with the shared angle scan instead of
                            each method's own direct rotation estimator.
      --dither_mode {full,targeted}
                            'full' (default) aligns all dither pairs, 'targeted' only the
                            pairs needed to recover failed science alignments.
      --scale-ref           Convert the reference to MUSE units and fit FLUX_SCALE and
                            BACKGROUND (see the flux scaling page).
      --ref_filter REF_FILTER
                            Filter of the reference for the unit conversion. Default is WFI_BB.
      --ref_unit REF_UNIT   Unit of the reference (e.g. uJy), used instead of its BUNIT.
      --n_cores N_CORES     Number of CPU cores to use: independent alignments run at
                            the same time in this many worker processes, one core each.
                            Default is 1.

``--n_cores`` works as in the :ref:`hybrid run <n_cores>`.

See :ref:`alignment methods <methods>` (and how :ref:`bright stars <bright_star_filter>`
are handled), :ref:`angle scan <angle_scan>`,
:ref:`reference flux scaling <scale_ref>` and :ref:`dither alignment <dithers>`
(consistency check, ``--distance_threshold``, ``--fail_threshold``). For
``--rotate_grid``, see :ref:`common grid <common_grid>`.
