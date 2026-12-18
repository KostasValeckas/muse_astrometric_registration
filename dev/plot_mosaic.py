"""
Make the mosaic QA (``mosaic.plot_mosaic_difference``) of a finished run,
without running the alignment again: the whole observation with the original
and with the corrected WCS, compared with the reference.

Written to ``--images_dir`` (default: ``final_difference_images`` of a hybrid
run, else ``aligment_QA/science`` of a single method run):
``difference_image_mosaic_{table}.webp`` and ``mosaic_{table}.fits``.

Example::

    python dev/plot_mosaic.py results/NGC0628 NGC0628_sorted.json
"""

import json
import pathlib
import sys

# the run manifest helper of the replot script
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from replot_final_difference_images import find_run_manifest  # noqa: E402


if __name__ == "__main__":

    import argparse
    import time

    start_time = time.perf_counter()

    parser = argparse.ArgumentParser(
        description="Mosaic QA of a finished run (whole observation before / after "
        "the alignment)."
    )

    parser.add_argument(
        "output_dir",
        type=str,
        help="Output directory of the run (hybrid or single method).",
    )

    parser.add_argument(
        "config_file",
        type=str,
        help="Configuration file of the run (gives the exposures, in the order of "
        "the rows of the output table).",
    )

    parser.add_argument(
        "--table",
        type=str,
        default="Hybrid",
        help="Method name of the output table ({table}_alignment_output_table.fits "
        "in output_dir). Default is Hybrid.",
    )

    parser.add_argument(
        "--input_dir",
        type=str,
        default=None,
        help="Directory of the exposures. Default: from the run manifest.",
    )

    parser.add_argument(
        "--ref_file_path",
        type=str,
        default=None,
        help="The reference image. Default: from the run manifest.",
    )

    parser.add_argument(
        "--images_dir",
        type=str,
        default=None,
        help="Where to write the plot and the FITS file (see the module docstring).",
    )

    args = parser.parse_args()

    # no display on the cluster
    import matplotlib

    matplotlib.use("Agg")

    from muse_astrometric_registration.logger import get_logger, format_elapsed
    from muse_astrometric_registration.mosaic import plot_mosaic_difference

    output_dir = pathlib.Path(args.output_dir)

    manifest = find_run_manifest(output_dir)
    input_dir = args.input_dir or manifest.get("input_dir")
    reference_file = args.ref_file_path or manifest.get("reference_file")

    if input_dir is None or reference_file is None:
        raise ValueError("No run manifest found: give --input_dir and --ref_file_path.")

    if args.images_dir is not None:
        images_dir = pathlib.Path(args.images_dir)
    elif args.table == "Hybrid":
        images_dir = output_dir / "final_difference_images"
    else:
        images_dir = output_dir / "aligment_QA" / "science"

    images_dir.mkdir(parents=True, exist_ok=True)
    logger = get_logger(str(images_dir))

    with open(args.config_file) as f:
        config = json.load(f)

    plot_mosaic_difference(
        output_dir / f"{args.table}_alignment_output_table.fits",
        config,
        input_dir,
        reference_file,
        images_dir,
        args.table,
        logger=logger,
    )

    logger.info(
        f"Mosaic QA done in {format_elapsed(time.perf_counter() - start_time)}"
    )
