"""
Logging module.

Taken from: https://github.com/KostasValeckas/PyLongslit/blob/main/pylongslit/logger.py
"""

import logging
from colorama import Fore, Style, init
from datetime import datetime
from pathlib import Path


def get_logger(output_path, logger_name="musealign"):
    """
    Create and configure a logger.

    Parameters
    ----------
    output_path : str or Path
        The directory where the log file will be saved.

    logger_name : str, optional
        The name of the logger. Default is "musealign".

    Returns
    -------
    logger : logging.Logger
        Configured logger object.
    """

    # Initialize colorama
    init(autoreset=True)

    # Create a custom logger
    logger = logging.getLogger(logger_name)

    # Close and remove leftover handlers. Iterate over a copy: removing from
    # the list being iterated skips every second handler, which then keeps
    # writing the next run into the previous log file
    for handler in list(logger.handlers):
        handler.close()
        logger.removeHandler(handler)

    # Configure logging level
    logger.setLevel(logging.INFO)

    output_path = Path(output_path) if isinstance(output_path, str) else output_path
    log_file_path = output_path / datetime.now().strftime(
        "aligment_log_%Y-%m-%d_%H-%M-%S.log"
    )

    # we add different information when we print to console and when we write to
    # file, so we need two handlers
    fh = logging.FileHandler(log_file_path)
    ch = logging.StreamHandler()

    # Create a custom formatter - this allows different colors for different log levels
    class CustomFormatter(logging.Formatter):
        """Formatter that colours the level name by level (used for the console only)."""

        def format(self, record):
            """Format a copy of the record with a coloured level name."""
            # color a copy of the record - the record is shared between the
            # handlers, and changing it here would put the color codes into
            # the log file as well
            record = logging.makeLogRecord(record.__dict__)
            if record.levelno == logging.INFO:
                record.levelname = f"{Fore.GREEN}{record.levelname}{Style.RESET_ALL}"
            elif record.levelno == logging.WARNING:
                record.levelname = f"{Fore.YELLOW}{record.levelname}{Style.RESET_ALL}"
            elif record.levelno == logging.ERROR:
                record.levelname = f"{Fore.RED}{record.levelname}{Style.RESET_ALL}"
            elif record.levelno == logging.CRITICAL:
                record.levelname = (
                    f"{Fore.RED}{record.levelname}{Style.BRIGHT}{Style.RESET_ALL}"
                )
            return super().format(record)

    # For filelogging we add the dates, for console logging we don't
    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(filename)s:%(lineno)d - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    color_formatter = CustomFormatter(
        "%(name)s - %(levelname)s - %(filename)s:%(lineno)d - %(message)s"
    )

    fh.setFormatter(formatter)
    ch.setFormatter(color_formatter)

    # Add both handlers to the logger
    logger.addHandler(fh)
    logger.addHandler(ch)

    # Log messages
    logger.info("Logger initialized. Log will be saved in " + fh.baseFilename + ".")

    return logger


def format_elapsed(seconds):
    """
    Format a duration in seconds as "1 h 02 min 03.4 s" (leading zero units
    are left out), for the execution time log lines.
    """
    hours, rest = divmod(float(seconds), 3600)
    minutes, secs = divmod(rest, 60)

    if hours >= 1:
        return f"{int(hours)} h {int(minutes):02d} min {secs:04.1f} s"
    if minutes >= 1:
        return f"{int(minutes)} min {secs:04.1f} s"
    return f"{secs:.1f} s"


# environment variables read by the thread pools of the numerical libraries
# (OpenMP, OpenBLAS, MKL, Apple Accelerate, numexpr) when they are loaded
THREAD_LIMIT_VARIABLES = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


def limit_cores(n_cores):
    """
    Limit the number of CPU cores (threads) the run uses (`--n_cores`).

    The pipeline itself runs in one thread; the cores are used by the thread
    pools of the numerical libraries (OpenBLAS / MKL of numpy and scipy,
    OpenMP), which by default start one thread per core of the machine, also
    on a cluster node where the job was given fewer. Two steps, since some
    libraries are already loaded when the command line is read (e.g. numpy,
    imported by the command module) and others only later:

    1. Set the environment variables in `THREAD_LIMIT_VARIABLES`, read by the
       libraries that are loaded from now on.
    2. Limit the thread pools of the libraries that are already loaded, with
       threadpoolctl. The limits stay for the whole run.

    Call it right after the command line is parsed, before the heavy imports.
    The pipeline commands always call it with 1 (their `--n_cores` is the number
    of worker processes, see `AlignmentPipeline._run_alignments`);
    `manual_alignment` with its `--n_cores`.

    Parameters
    ----------
    n_cores : int or None
        Maximum number of threads per thread pool. None: no limit (the default
        of the libraries).
    """
    import os

    if n_cores is None:
        return

    if n_cores < 1:
        raise ValueError(f"--n_cores must be at least 1, got {n_cores}.")

    for variable in THREAD_LIMIT_VARIABLES:
        os.environ[variable] = str(n_cores)

    from threadpoolctl import threadpool_limits

    threadpool_limits(limits=n_cores)


def log_run_environment(logger):
    """
    Log what is needed to reproduce / debug a run: the git commit of the code
    (and whether it has local changes), host, Python and package versions, the
    command line, the working directory and the batch job id (SLURM).

    Never raises: anything that cannot be determined is logged as unknown.
    """
    import os
    import platform
    import subprocess
    import sys

    repo_dir = Path(__file__).resolve().parent

    def _git(*args):
        """Run a git command in the code directory and return its output, or None if it fails."""
        try:
            out = subprocess.run(
                ["git", "-C", str(repo_dir), *args],
                capture_output=True,
                text=True,
                timeout=10,
            )
            return out.stdout.strip() if out.returncode == 0 else None
        except Exception:
            return None

    # only a git checkout of this repository counts (its root holds the
    # package): an installed copy (pip, site-packages) can lie inside an
    # unrelated repository, e.g. a virtual environment in a project directory
    toplevel = _git("rev-parse", "--show-toplevel")
    in_checkout = toplevel is not None and Path(toplevel).resolve() == repo_dir.parent

    commit = branch = changes = None
    if in_checkout:
        commit = _git("log", "-1", "--format=%h %cd %s", "--date=iso")
        branch = _git("rev-parse", "--abbrev-ref", "HEAD")
        changes = _git("status", "--porcelain", "--untracked-files=no")

    if commit is None:
        # installed package (e.g. from PyPI): its version is the code version
        try:
            from importlib.metadata import version as _version

            logger.info(
                f"Code version: musealign {_version('musealign')} (installed "
                f"package, not a git checkout), from {repo_dir}"
            )
        except Exception:
            logger.warning(
                f"Code version: unknown (no git checkout and no installed package "
                f"at {repo_dir})."
            )
    else:
        logger.info(f"Code version: {commit} (branch {branch}), from {repo_dir}")
        if changes:
            logger.warning(
                "Code has uncommitted local changes:\n      "
                + "\n      ".join(changes.splitlines())
            )

    logger.info(
        f"Host: {platform.node()}, Python {platform.python_version()} "
        f"({sys.executable})"
    )

    try:
        from importlib.metadata import version, PackageNotFoundError
    except ImportError:
        version = None

    # spacepylot is bundled (_vendor), its version is the one of this package
    packages = (
        "musealign",
        "numpy",
        "scipy",
        "astropy",
        "reproject",
        "scikit-image",
        "matplotlib",
        "astroalign",
        "sep",
    )
    versions = []
    for package in packages:
        try:
            versions.append(f"{package} {version(package)}")
        except Exception:
            versions.append(f"{package} ?")
    logger.info("Packages: " + ", ".join(versions))

    # threads per thread pool of the loaded numerical libraries (--n_cores)
    try:
        from threadpoolctl import threadpool_info

        pools = threadpool_info()
        if pools:
            logger.info(
                "Thread pools: "
                + ", ".join(
                    f"{pool['internal_api']} {pool['num_threads']} threads"
                    for pool in pools
                )
            )
    except Exception:
        logger.info("Thread pools: unknown")

    logger.info(f"Command line: {' '.join(sys.argv)}")
    logger.info(f"Working directory: {os.getcwd()}")

    job = {
        key: os.environ[key]
        for key in (
            "SLURM_JOB_ID",
            "SLURM_JOB_NAME",
            "SLURM_CPUS_PER_TASK",
            "SLURM_MEM_PER_NODE",
            "OMP_NUM_THREADS",
        )
        if key in os.environ
    }
    if job:
        logger.info(
            "Batch environment: " + ", ".join(f"{k}={v}" for k, v in job.items())
        )


def exit_on_sigterm():
    """
    Turn SIGTERM (sent e.g. by SLURM when the time limit is reached, before
    the job is killed) into a SystemExit, so the pipeline logs the run as
    ABORTED with the traceback (where it was) instead of dying silently.
    """
    import signal

    def _handler(signum, frame):
        """Turn SIGTERM into SystemExit, so the run is logged as ABORTED."""
        raise SystemExit(f"Received signal {signum} (SIGTERM), stopping.")

    try:
        signal.signal(signal.SIGTERM, _handler)
    except (ValueError, OSError):
        # not in the main thread / not supported: keep the default
        pass


def peak_memory_mb():
    """
    Peak resident memory of this process in MB (Linux / macOS), or NaN if it
    cannot be determined. Logged per pointing, so a memory leak (or a job
    killed for memory) can be traced in the log.
    """
    try:
        import resource
        import sys

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # kilobytes on Linux, bytes on macOS
        return peak / (1024.0**2) if sys.platform == "darwin" else peak / 1024.0
    except Exception:
        return float("nan")
