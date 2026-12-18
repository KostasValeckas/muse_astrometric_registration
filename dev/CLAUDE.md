# CLAUDE.md - context for AI-driven development

Context for AI coding assistants working on `musealign`.
Read this before changing the code. The user documentation is in `docs/` (Sphinx,
published on Read the Docs); `docs/develop.rst` describes the architecture.

## Version control: hands off

- **Never run git commands in this repository**: no commits, pushes, pulls,
  branches, checkouts, merges, rebases, resets, stashes or tags. The maintainers
  do all version control themselves.
- **Never set yourself as a co-author or credit yourself**: no `Co-Authored-By`
  lines, no "Generated with ..." notes, in commits, pull requests or files.
- When a change is ready, say which files changed and leave committing to the
  maintainers.

## What the code does

Astrometric registration of MUSE images (small field of view, slicer / reprojection
artifacts, few or no point sources): every exposure is aligned to a reference image
(e.g. a WFI R-band image), and the result is an output table with RA / Dec offsets,
a rotation angle (and optionally FLUX_SCALE / BACKGROUND) per exposure, plus QA
plots for every alignment. Robustness comes from several alignment methods and
automated cross-checks (forward / reverse round trips, dither - dither alignments,
composition of transforms to recover failed alignments).

## Repository map

The code is the package `musealign/` (installable with pip,
`setup.cfg`; internal imports are absolute: `from musealign.X
import ...`). Its three entry points are commands (`console_scripts`), each
calling `main()` of its module:

- `musealign-single` -> `run.py`
- `musealign-hybrid` -> `hybrid_pipeline.py`
- `musealign-manual` -> `manual_alignment.py`

Modules (in `musealign/`):

- `run.py` - single method run (`--method`), one `AlignmentPipeline`.
- `hybrid_pipeline.py` - hybrid run: secondary (OpticalFlow) and tertiary
  (PointSources) pipelines first, then the primary (FFT, angle scan on, targeted
  dither mode) with initial guesses read from their tables; merges the tables into
  `Hybrid_alignment_output_table.fits` and copies the final difference images.
- `pipeline.py` - `AlignmentPipeline`: per pointing, reproject dithers onto the
  WCS of dither 1 (with `--rotate_grid`, off by default: rotated along the
  field of view, angle from DROT POSANG, `geometry.reproject_dithers` /
  `field_aligned_grid`), crop NaN edges,
  reproject the reference; dither alignment
  (`align_dithers` full / `align_dithers_targeted`); science alignment both ways
  (`_science_forward_reverse`); recovery by composition
  (`_recover_science_alignments`); QA report; output table, flux normalisation,
  final difference images.
- `methods.py` - `AligmentMethod` (abstract base: angle scan, QA helpers, QA
  buffering, error handling) and `NoAlignment`, `PointSources`, `FFT`,
  `OpticalFlow`. By far the largest file.
- `geometry.py` - reprojection (5th-order NaN-safe spline,
  `interpolate_nan_safe`, `RESAMPLING_ORDER`), rotated common grid,
  `NorthUpDisplay`, 3x3 transform matrices
  (`transformation_matrix`, `compose_transformations`, `inverse_transformation`,
  `matrix_to_parameters`), pixel <-> sky conversions.
- `flux.py` - `--scale-ref` (borrowed from pymusepipe, MIT): unit conversion,
  FLUX_SCALE / BACKGROUND fit, WFI unit fix.
- `IO.py`, `filters.py`, `stats.py`, `logger.py` - I/O, filters,
  robust statistics / ternary search, logging and run environment.
- `manual_alignment.py` - interactive manual alignment of one exposure.
- `mosaic.py` - mosaic QA at the end of a run (`AlignmentPipeline(mosaic_QA=True)`,
  off for the methods of a hybrid run, which makes it for the hybrid table): all
  exposures with a result on one north-up grid with the original and with the
  table-corrected WCS (applied as the ESO MUSE pipeline does, so it checks the
  table convention end to end), compared with the reference; WebP + FITS.
- Every run writes `run_manifest.json` (reference file and input directory) to its
  output directory; `manual_alignment.py` and the `dev/` replot scripts read it.
- `_vendor/spacepylot/` - bundled copy of the spacepylot fork
  (https://github.com/KostasValeckas/spacepylot, MIT, not on PyPI, so it cannot be
  a dependency). Only its TV-L1 optical flow field is used; the rigid fit is done
  in `OpticalFlow.fit_flow_transform`. Do not edit it here: changes go into the
  fork and are copied in. The local changes to the copy are listed in
  `_vendor/__init__.py` (e.g. the `scipy.odr` import, deprecated and removed in
  SciPy 1.19, is made only inside the never-called `regress_odr`); keep them when
  copying again.
- `dev/` - helper scripts, configuration files, and the worked example data
  (`NGC1365_short.json`, `NGC1365_short/`, ESO data under CC BY 4.0, see
  `dev/NGC1365_short/README.md`):
  - `sorter.py` - makes the JSON configuration file from a directory of exposures.
  - `replot_final_difference_images.py` - redraws the final difference images of a
    finished run with the flux normalisation, without aligning again.
  - `plot_mosaic.py` - makes the mosaic QA (`mosaic.py`) of a finished run.
  - `convert_hybrid_table.py` - copy of an output table for pymusepipe (drops rows
    without a result, optional column renaming and sign flips). Tables with
    `OFFCONV = 'MUSE'` are already in the pymusepipe convention (no sign flips);
    its docs page is a draft.
  - `stripe_orientation.py` - experiment: orientation of the MUSE slicer pattern
    from the residual stripes in the difference images. Not part of the pipeline.
- `docs/` - Sphinx documentation; `docs/pictures/` holds its figures.
- `.github/workflows/publish_to_pypi.yaml` - builds and tests the wheel on every
  push / PR; publishes to PyPI on a `v<version>` tag (must match `setup.cfg`),
  to TestPyPI on a manual run. See `docs/develop.rst` (Releasing).
- `tests/` - only an import smoke test (`pytest tests`, against the installed
  package).

## Running

Install the package in editable mode from the repository root (`pip install -e .`;
`requirements.txt` holds the exact tested versions), then, from the repository
root:

```bash
# worked example / smoke test (~15-20 min on a laptop, mostly the FFT stage)
musealign-hybrid dev/NGC1365_short.json \
    dev/NGC1365_short/NGC1365_Rc_flux_nosky_cutout_P01.fits \
    --input_dir dev/NGC1365_short --output_dir NGC1365_short_HYBRID --plot_headless

# single method run
musealign-single CONFIG.json REFERENCE.fits --input_dir DIR --output_dir OUT --method FFT
```

- Pipeline runs are slow (minutes to hours). Do not start long runs on your own:
  give the maintainers the command to run.
- `pytest tests` only checks that the modules import; the worked example is the
  end-to-end check.
  Its expected results (all 4 exposures aligned by FFT, translations within
  ~0.2 px of OpticalFlow / PointSources) are in `docs/worked_example.rst`.
- Before analysing any results, check the `Code version:` line at the top of the
  log: results from a stale checkout look plausible but are not from the current
  code. A pip-installed copy (no git checkout) logs the package version
  instead (`logger.log_run_environment`).
- Write run outputs outside the repository (they are large and not tracked).
- Docs: `pip install -r docs/requirements.txt`, then
  `sphinx-build -b html docs <out_dir>`. The build should have no warnings. Pages
  marked as drafts are excluded in `docs/conf.py` (`exclude_patterns`) and must not
  be linked.

## Coding conventions (follow the existing style)

- black-like formatting, multi-line calls with trailing commas.
- numpy-style docstrings (Parameters / Returns with `-----` underlines).
- Logging with f-strings. In the methods (`methods.py`) the logger is optional:
  `if self.logger: self.logger.info(...)`. `AlignmentPipeline` always creates one
  (`get_logger`) and calls `self.logger.info(...)` directly.
- Short lowercase inline comments; section banners `# ---` / `# Title` / `# ---`;
  `# TODO:` for known shortcuts.
- Keep the existing identifier spellings, even the misspelled ones
  (`AligmentMethod`, `aligment_method`, `plot_failed_aligment`, `aligment_QA`,
  `aligment_log_*.log`, `failed_aligment_*.webp`, `succes_table` / `sucess_table`):
  they are part of file names and the API.
- QA plots go to `self.QA_path`, with `{obs_name}_{self.name}` in the file name,
  saved with `_save_QA_figure` / `IO.save_QA_plot` as WebP (`IO.QA_EXTENSION`);
  never call `savefig` directly.
- Errors: the mean of forward / reverse, errors half their difference; at least
  the method's own errors for flagged results and for methods with
  `errors_at_least_own` (PointSources: both directions fit the same sources).
- QA plots are shown north up: pass frames through `self._display(shape).image`
  and positions / vectors through `.points` / `.vectors` (`display_rotation` is
  the grid angle, set by the pipeline). Plots made outside the aligner use
  `NorthUpDisplay(shape, grid_angle)` directly.
- In `run.py` / `hybrid_pipeline.py` / `manual_alignment.py`, the command line
  code is in `main()`, and the heavy imports come after the matplotlib backend is
  chosen (`--plot_headless`).
- A new command needs a `main()` and an entry in `console_scripts` in
  `setup.cfg`; dependencies go into `install_requires` there (minimum versions).
- `--n_cores` (single / hybrid): the number of worker processes of
  `AlignmentPipeline._run_alignments`, which runs batches of independent
  alignments (science alignments of a pointing, pairs of a full dither table) in
  processes forked from the pipeline (`_ALIGNMENT_BATCH`: aligner and frames are
  inherited, not pickled, so `QA_uncropped`'s id() keys stay valid; only the job
  index goes out, (result, suboptimal_reason) comes back, results in job order).
  Aligner state changed inside a worker is lost: anything the pipeline needs from
  a run must be in its return value or `suboptimal_reason`. Targeted dither links
  stay serial (each depends on the last). The commands always call
  `logger.limit_cores(1)` right after `parse_args()`, before the heavy imports:
  BLAS multi-threading was ~25 % slower than one thread on the NGC1365 example
  (Dec 2026). `manual_alignment` keeps `--n_cores` as the thread limit (one
  alignment, nothing to run in parallel).

## Invariants that are easy to break

- **QA plots never cost results**: an exception in the pointing loop of
  `AlignmentPipeline._run` writes all exposures of the pointing as failed, so
  QA plots made there go through `_QA_plot_safely` (logs the error, returns
  None). `IO.save_QA_plot` lowers the dpi of figures beyond the WebP limit
  (`WEBP_MAX_PIXELS`, 16383 px): the report of NGC3221 field D (40 dithers)
  crashed on it after 4.5 h of FFT (Dec 2026).
- **`run()` contract**: every method returns
  `((tx, ty), rotation, (tx_err, ty_err), rotation_err, success)`, or
  `self.FAILED_RETURN`. The pipeline creates methods as
  `Method(QA_path=..., logger=...)`; all other constructor arguments need
  defaults. New methods must be registered in the `switcher` dicts of `run.py` and
  `hybrid_pipeline.py`.
- **Rotation convention** (internal): degrees, positive counter-clockwise with
  origin upper (numpy array as read by astropy, `scipy.ndimage.rotate`). An
  alignment is the correction of the input: rotate about the frame centre, then
  shift. In `geometry.transformation_matrix`, theta = -rotation_deg. Any sign error
  here silently corrupts composed alignments. The user-facing description is in
  `docs/output.rst` (label `rotation_convention`).
- **Output table convention** (ESO MUSE pipeline / pymusepipe, `OFFCONV = 'MUSE'`
  in the table header, `IO.OFFSET_CONVENTION_KEYWORD`): RA_OFFSET / DEC_OFFSET =
  measured - true sky position of the pointing position (CRVAL of the exposure),
  to be subtracted, no cos(Dec); ROTANGLE = -internal rotation; rotation about the
  pointing position (`AlignmentPipeline.science_pivots`). Converted only when a
  table is written (`geometry.alignment_to_table_offsets`) and back when one is read
  (`geometry.table_offsets_to_alignment`); tables without the keyword are in the
  old convention (offsets added to CRVAL, rotation about the frame centre) and
  are still read that way. Derived from the MUSE pipeline 2.11.5 and pymusepipe
  source, not yet tested on combined data. User-facing: `docs/output.rst` (label
  `offset_convention`).
- **Composition**: `compose_transformations(T1, T2)` = `T2 @ T1` (T1 first); a
  mirrored measurement is the matrix inverse. Dither tables: `table[a, b]` is the
  alignment a -> b. A dither aligned to itself is the identity and is not run.
- **QA buffering**: `__init_subclass__` wraps every subclass `run()`: QA figures
  saved with `_save_QA_figure` during a run are only written if it succeeds;
  exceptions in `run()` are logged and turned into a failed alignment (the run goes
  on). Nested runs (FFT direct fit before the scan) share the buffer.
- **Bright stars** (always on, no option): the same run() wrapper calls
  `_handle_bright_stars` before every outermost run, per the class attribute
  `bright_star_handling`: "crop" (FFT, OpticalFlow) aligns every alignment on
  `filters.star_free_rectangle` and converts the result back to the whole frame
  (`geometry.crop_parameters`, rotation about the frame centre; initial guesses
  converted into the crop), falling back to smoothing if the rectangle is too
  small; "smooth" (PointSources) smooths the stars in every alignment (science
  and dither alike). Star
  detection: `filters.remove_bright_stars_pair` (Moffat fit, star-like check incl.
  beta > 1.6 to keep galaxy nuclei, same stars and radius in both frames). The QA
  plot is written directly, not buffered. The pipeline's own frames (flux
  normalisation, final difference images) are untouched. Tested on NGC4535 P3
  and synthetic frames only.
- **Whole-frame QA plots**: the methods align cropped frames (NaN edges cut by
  `remove_nan_edges_dithers`, symmetric; star-free rectangle), but every QA image
  plot shows the whole frame. The pipeline registers each cropped array in
  `aligner.QA_uncropped` (`id(cropped)` -> (cropped, whole, (y0, y1, x0, x1)),
  `_register_uncropped`, reset per pointing); the run wrapper keeps the canvas of
  the running pair (`_QA_canvas`, composed with the star crop). Plots go through
  `_QA_view` / `_QA_whole_frame` (parameters converted with `crop_parameters`,
  `NorthUpDisplay(offset=...)` for overlays) and `_outline_aligned_area` (lime
  dashed). Unregistered frames are plotted as given. The replot script registers
  the same way.
- **Status codes** (tables and QA, constants `STATUS_*` in `pipeline.py`):
  1 direct and good (round trip <= `distance_threshold`, 0.1 px), 0.9 direct
  and sub-optimal (<= `fail_threshold`, 1 px), 0.5 composed or mirrored from
  good links, 0.4 composed through a sub-optimal link / anchor, 0.7
  inconsistent (round trip > `fail_threshold`, or only one direction; never
  written unless write_inconsistent), 0 failed, -1 not attempted (targeted
  dither mode). Sub-optimal results are written with ALIGNMENT_QUALITY
  SUBOPTIMAL (`QUALITY_COLUMNS` in `IO.py`) and warnings on the QA plots; the
  hybrid prefers any good result over a sub-optimal one. Use the helpers
  (`_is_usable_alignment`, `DIRECT_STATUSES`, `SUBOPTIMAL_STATUSES`) instead of
  comparing with literal codes.
- **FFT SNR ratio test** (`snr_ratio_min` 0.8, `snr_ratio_good` 0.9: accepted
  between them but flagged sub-optimal; the search prefers a run reaching 0.9)
  compares the main peak with the
  *weaker* of the two self-matches (input control and reference control, per sigma); the input's
  control peak alone still does the bias cancellation, the 0.05 px position check
  and the shape comparison.
- **Method-flagged results**: a method sets `self.suboptimal_reason` during run()
  (reset by the run() wrapper) when its own result is weak (FFT ratio 0.8 - 0.9,
  PointSources with 1 - 4 confirmed sources, which always uses the angle scan and
  a translation-only fit). The pipeline reads it after every run and caps the
  status at sub-optimal (science and dither links; errors at least the method's
  own). New methods can use the same flag.
- **OpticalFlow control-shift check** is a sanity gate with the tolerance of
  `fail_threshold` (set by the pipeline / manual tool on `control_tolerance`), not
  a precision requirement; precision is graded by the round trip only.
- **Errors come from the round trip**: a pair measured in both directions is
  reported as the mean of forward and inverted reverse, errors = half their
  difference (`_mean_of_directions`); the methods' own errors are not reported.
  Composed results add the round-trip errors of their links in quadrature.
- **Sky conversion** happens only when the output table is written, with the WCS
  of the pointing grid (dither 1), in the output table convention (above); errors
  go through the WCS Jacobian.
- **Wrong reference units stop the run**: `flux.FluxScaleError` (raised by the
  FLUX_SCALE check before the alignment, `--scale-ref`) must not be swallowed. The
  per-pointing `except Exception` blocks (pipeline, replot script) re-raise it
  first, and `run.py` / `hybrid_pipeline.py` turn it into `SystemExit`. Keep this
  when adding new error handling. `--ref_unit` overrides the `BUNIT` of the
  reference.
- **Angle scan**: the comparison window is sized from the expected translation
  (each method's translation-only fit at 0 degrees, else the initial guess, else
  the first measured translation). Fine scan: 25 points, +/- 0.15 degrees.

## Known limitations (do not "fix" silently, see docs/known_limitations.rst)

- Error estimates use simplifying assumptions and are not validated: the reported
  errors are half the forward / reverse difference (two estimates only; they miss
  errors shared by both directions). The angle scan error is too small (image
  noise shifts the whole scan curve).
- Direct rotation estimators of the methods disagree by ~0.1 degrees; the angle
  scan is the most stable, but can be pulled 0.2-0.9 degrees off.
- Angle scan metric (`_scan_difference_metric`): the old metric divided each frame
  by its own whole-frame median, which does not match their flux scales, so a
  scaled copy of the galaxy stayed in the difference and the minimum moved to a
  wrong alignment (reached by rotating, via the angle dependence of the
  translation). In the big run 19 of 300 FFT results; the direct FFT fit was right
  in all of them. Now `scan_flux_match = "linear"` (default) fits
  reference = a * input + b over the window at every angle; `"median"` keeps the
  old metric for comparisons. Do not go back to per-frame normalisation. Verified
  on NGC3596 pointing 2 and the worked example only; the big run has not been
  repeated with the fix.
- OpticalFlow outlier threshold: the upper limit of the adaptive threshold is
  `residual_threshold_max` (1.0 px); the RANSAC step keeps `residual_threshold`
  (0.5 px). The old limit of 0.5 px (tuned on synthetic data, residual scatter
  ~0.07 px) kept only ~25% of the vectors on real data (core scatter ~0.35 px).
  Checked on the worked example only, not on the big run.
- Some WFI references have `BUNIT = 'mJy'` with data in microJansky
  (`ZUNIT = 'micro Jansky'`); `--scale-ref` checks FLUX_SCALE before the alignment
  and fixes this known case, otherwise stops. The alignment itself is unit
  independent (PointSources' bright-source filter is relative to each frame,
  `filters.BRIGHT_SOURCE_SIGMA`).
- File names with `:` (raw MUSE products) cannot be checked out on Windows; the
  shipped example files use `-` instead.
