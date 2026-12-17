#!/usr/bin/env python3
"""Run only the *training* stages of one or more Gen-COMPAS iterations.

The full loop is::

    train_diffusion -> [train_committor] -> sample_diffusion ->
    [clustering | committor_slice] -> occupancy -> namd -> riteweight -> fel_estimate

This script runs nothing but the two training stages, once per requested
iteration, through the same code path the workflow itself uses (identical
``effective_config.yaml``, identical manifest bookkeeping, identical isolated
subprocess per stage).  It therefore reproduces exactly what
``workflow.py --start-at train_diffusion --stop-after train_committor`` would do,
but it resolves the per-iteration asymmetry for you:

    iteration 0   only ``train_diffusion``   (no committor exists yet)
    iteration >=1 ``train_diffusion`` + ``train_committor``

and it prints the *training form* that was resolved for each iteration before
running it - data source, warm-start checkpoint, epochs, learning rate, sampling
noise and target-selection rule - which is what actually changes between
iterations.

Usage::

    cd examples/0.DEMO_Trp-cage

    # what would each iteration train on / with? (nothing is executed)
    ../../.venv/bin/python ../../train_iterations.py --config trpcage.workflow.yaml \\
        --iteration 0 1 2 3 4 5 6 --dry-run

    # actually train iterations 1 and 2
    ../../.venv/bin/python ../../train_iterations.py --config trpcage.workflow.yaml \\
        --iteration 1 2

    # ... and keep one log per iteration under logs/
    ../../.venv/bin/python ../../train_iterations.py --config trpcage.workflow.yaml \\
        --iteration 1 2 --log-dir logs

    # skip stages already marked completed in the iteration manifest
    ../../.venv/bin/python ../../train_iterations.py --config trpcage.workflow.yaml \\
        --iteration 3 --resume

Like the workflow itself, this must be launched from the directory the YAML was
written for: the demo config resolves ``root_dir`` and every data path relative
to the current working directory.  The script warns when ``root_dir`` does not
exist, which is the usual symptom of running it from the wrong directory.
"""

from __future__ import annotations

import argparse
import contextlib
import os
import sys
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common.config import load_config, resolve_iteration_config  # noqa: E402
import workflow  # noqa: E402


def training_steps(iteration: int) -> tuple[str, str]:
    """Return ``(start_at, stop_after)`` selecting this iteration's training stages."""
    if iteration == 0:
        # Iteration 0 has no committor yet: train_committor/committor_slice are
        # deliberately absent from BOOTSTRAP_STEPS.
        return "train_diffusion", "train_diffusion"
    return "train_diffusion", "train_committor"


@contextlib.contextmanager
def tee_stdout(target: Path):
    """Write everything the process emits to stdout to ``target`` as well.

    The workflow runs every stage in a child process, so a Python-level
    ``contextlib.redirect_stdout`` would miss all of the training output.  This
    swaps the process-wide file descriptor 1 for a pipe and pumps the bytes to
    both the real stdout and the log file, which captures the children too.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    read_fd, write_fd = os.pipe()
    saved_stdout = os.dup(1)
    log = open(target, "a", buffering=1, encoding="utf-8", errors="replace")

    def pump():
        try:
            while True:
                chunk = os.read(read_fd, 65536)
                if not chunk:
                    break
                os.write(saved_stdout, chunk)
                log.write(chunk.decode("utf-8", "replace"))
                log.flush()
        finally:
            os.close(read_fd)

    sys.stdout.flush()
    os.dup2(write_fd, 1)
    os.close(write_fd)
    thread = threading.Thread(target=pump, daemon=True)
    thread.start()
    try:
        yield
    finally:
        sys.stdout.flush()
        # Restoring fd 1 also closes the pipe's last write end, so the pump sees
        # EOF after draining.  It must run *before* the join: closing
        # ``saved_stdout`` while the pump still holds it would make the pump fail
        # with EBADF and silently drop the tail of the log.
        os.dup2(saved_stdout, 1)
        thread.join()
        os.close(saved_stdout)
        log.close()


def missing_mark(path: Any) -> str:
    """Flag a training input that is not on disk (usually a wrong cwd)."""
    items = path if isinstance(path, (list, tuple)) else [path]
    return "" if all(os.path.exists(str(item)) for item in items) else "   <-- MISSING"


def describe(config: Mapping[str, Any], iteration: int) -> None:
    """Print the resolved training form for one iteration."""
    generative = config["Generative"]
    diffusion = generative["diffusion"]
    training = generative["training"]
    inference = generative["inference"]
    vcn = config["VCN"]
    riteweight = config["RiteWeight"]
    start, stop = training_steps(iteration)

    print(f"\n--- iteration {iteration}: {' -> '.join([start] if start == stop else [start, stop])} ---")
    print(f"  run dir            : {config['Workflow']['runtime']['iteration_dir']}")
    print(f"  diffusion data     : {generative['data']['dcd_path']}"
          f"{missing_mark(generative['data']['dcd_path'])}")
    print(f"  diffusion topology : {generative['data']['topology_path']}"
          f"{missing_mark(generative['data']['topology_path'])}")
    print(f"  diffusion epochs   : {training['epochs']}   lr={training['lr']}   "
          f"batch={training['batch_size']}")
    print(f"  diffusion schedule : {diffusion['timesteps']} steps, {diffusion['beta_schedule']}")
    init_checkpoint = generative.get("init_checkpoint_path")
    print(f"  diffusion init     : {init_checkpoint or 'from scratch'}"
          f"{missing_mark(init_checkpoint) if init_checkpoint else ''}")
    print(f"  sampling noise     : {inference['noise_scale']}   samples={inference['num_samples']}")

    if iteration == 0:
        print("  committor (VCN)    : not trained in iteration 0 (no RiteWeight labels yet)")
    else:
        print(f"  vcn training table : {vcn['traj_fns']}{missing_mark(vcn['traj_fns'])}")
        print(f"  vcn coords         : {vcn['dcdfile']}{missing_mark(vcn['dcdfile'])}")
        print(f"  vcn lag            : time_shift={vcn['time_shift']} x stride={vcn['stride']}")
        print(f"  vcn optimizer      : epochs={vcn['epochs']} lr={vcn['learning_rate']} "
              f"patience={vcn['patience']} k={vcn['k']} val_ratio={vcn['val_ratio']}")

    print(f"  riteweight source  : {riteweight['io']['out']}   "
          f"(clusters={riteweight['riteweight']['n_clusters']}, lag={riteweight['riteweight']['lag']})")
    print(f"  md targets from    : "
          f"{'clustering (k-means representatives)' if iteration == 0 else 'committor slice q in [0.4, 0.6]'}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--config", required=True, help="minimal or full YAML config")
    parser.add_argument("--iteration", type=int, nargs="+", required=True,
                        help="iterations to train, in order, for example: 0 1 2")
    parser.add_argument("--resume", action="store_true",
                        help="skip training stages already marked completed in the manifest")
    parser.add_argument("--log-dir", default=None, metavar="DIR",
                        help="also write each iteration's full output to "
                             "<DIR>/iter<N>_train.log (appended); console output is unchanged")
    parser.add_argument("--dry-run", action="store_true",
                        help="print the resolved training form only; run nothing")
    args = parser.parse_args(argv)

    base_config = load_config(args.config)
    root_dir = base_config.get("Workflow", {}).get("root_dir")
    if root_dir and not Path(root_dir).expanduser().is_dir():
        print(f"[warn] Workflow.root_dir {root_dir!r} does not exist relative to the "
              f"current directory ({os.getcwd()}).  Relative paths are resolved "
              f"against the cwd, so launch this from the directory the YAML was "
              f"written for.")

    for iteration in args.iteration:
        config = resolve_iteration_config(base_config, iteration)
        if args.dry_run:
            describe(config, iteration)
            continue

        log_path = (Path(args.log_dir) / f"iter{iteration}_train.log"
                    if args.log_dir else None)
        with (tee_stdout(log_path) if log_path else contextlib.nullcontext()):
            if log_path is not None:
                print(f"=== iteration {iteration} | "
                      f"{datetime.now().astimezone().isoformat(timespec='seconds')} | "
                      f"config={os.path.abspath(args.config)} ===")
            describe(config, iteration)
            start, stop = training_steps(iteration)
            workflow.run_iteration(
                base_config,
                iteration,
                start_at=start,
                stop_after=stop,
                resume=args.resume,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
