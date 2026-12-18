"""
Run src/metric_learning_run.py with EWMA checkpoint selection (ewma_selection.py) and
training stopped after the last checkpoint (stop_at_last_checkpoint.py).

The script doesn't have its own flags; all arguments (or those after --) are passed to
metric_learning_run.py. It passes --dataset ag_news, --n_classes 4, --n_passes 10, --lr
0.005, --reg_lambda 0.002, --max_iter 5000, --val_by loss, --val_repeats 1, --epsilon
0.01 and --d_out 64 first, so passing any of them overrides it (keep --val_by loss;
ewma_selection.py requires it).

Does not save training diagnostics (ot_diagnostics.py). The thesis runs exported
XLA_FLAGS=--xla_gpu_enable_triton_gemm=false.

Usage (from repo root):
  python experiments/rq3_sensitivity/run_maxiter.py -- --models word2vec ...
"""

import argparse
import os
import runpy
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))

import stop_at_last_checkpoint  # noqa: E402

import ewma_selection  # noqa: E402
import metric_learning  # noqa: E402  (before anything imports jax)

argv = sys.argv[1:]
own, fwd = (
    (argv[: argv.index("--")], argv[argv.index("--") + 1 :])
    if "--" in argv
    else ([], argv)
)
ap = argparse.ArgumentParser()
args = ap.parse_args(own)

stop_at_last_checkpoint.install(ewma_selection)  # before ewma_selection.patch
ewma_selection.patch(metric_learning, install_diag=None, diag_dir=None)

sys.argv = [
    "metric_learning_run.py",
    "--dataset",
    "ag_news",
    "--n_classes",
    "4",
    "--n_passes",
    "10",
    "--lr",
    "0.005",
    "--reg_lambda",
    "0.002",
    "--max_iter",
    "5000",
    "--val_by",
    "loss",
    "--val_repeats",
    "1",
    "--epsilon",
    "0.01",
    "--d_out",
    "64",
] + fwd
runpy.run_path(os.path.join(ROOT, "src", "metric_learning_run.py"), run_name="__main__")
