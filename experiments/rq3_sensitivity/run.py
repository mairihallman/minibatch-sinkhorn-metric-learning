"""
Run src/metric_learning_run.py with EWMA checkpoint selection (ewma_selection.py).

IMPORTANT! Pass this script's flags before -- and metric_learning_run.py arguments after
--; without --, all arguments go to metric_learning_run.py and everything breaks. This
script passes --dataset ag_news, --n_classes 4, --n_passes 10, --lr 0.005, --reg_lambda
0.002, --max_iter 100, --val_by loss and --val_repeats 1 first, so passing any of them
overrides it (keep --val_by loss; ewma_selection.py requires it).

  --ot_diag_dir DIR          save training diagnostics to DIR/{model}_seed{seed}.npz
                             (ot_diagnostics.py): singular values of L, regularized OT
                             costs, coupling KL divergences and resolved epsilons.
                             Aborted seeds are renamed to {model}_seed{seed}_failed.npz.
  --sv_at {step,checkpoint}  when to log singular values of L. step logs before every
                             attempted update, including skipped ones. checkpoint
                             (default) logs at update 0, after the first attempt, and
                             every max(1, 12800 // batch_size) applied updates.
  --ot_at {step,checkpoint}  same schedule for the Sinkhorn diagnostics. step uses each
                             attempt's sampled batches; checkpoint (default) uses the
                             same training batches every time (all between- and
                             within-class pairs).

--sv_at and --ot_at only apply when --ot_diag_dir is set. They don't log on
validation-loss calls. The thesis runs exported
XLA_FLAGS=--xla_gpu_enable_triton_gemm=false.

Usage (from repo root):
  python experiments/rq3_sensitivity/run.py --ot_diag_dir DIR -- \\
    --models word2vec --epsilon 0.1 ...
"""

import argparse
import os
import runpy
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))

import ewma_selection  # noqa: E402
import metric_learning  # noqa: E402  (before anything imports jax)
import ot_diagnostics  # noqa: E402

argv = sys.argv[1:]
own, fwd = (
    (argv[: argv.index("--")], argv[argv.index("--") + 1 :])
    if "--" in argv
    else ([], argv)
)
ap = argparse.ArgumentParser()
ap.add_argument("--ot_diag_dir", default=None)
ap.add_argument("--sv_at", choices=["step", "checkpoint"], default="checkpoint")
ap.add_argument("--ot_at", choices=["step", "checkpoint"], default="checkpoint")
args = ap.parse_args(own)

install_diag = None
if args.ot_diag_dir is not None:

    def install_diag(module):
        ot_diagnostics.install(
            module, args.ot_diag_dir, ot=True, sv_at=args.sv_at, ot_at=args.ot_at
        )


ewma_selection.patch(
    metric_learning, install_diag=install_diag, diag_dir=args.ot_diag_dir
)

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
    "100",
    "--val_by",
    "loss",
    "--val_repeats",
    "1",
] + fwd
runpy.run_path(os.path.join(ROOT, "src", "metric_learning_run.py"), run_name="__main__")
