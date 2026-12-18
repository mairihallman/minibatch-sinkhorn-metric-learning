"""
Run src/metric_learning_run.py with the Gaussian-kernel MMD loss (mmd_objective.py).

Pass metric_learning_run.py arguments after --. This script passes --n_passes 20,
--batch_size 128, --max_iter 100, --val_by precision and --val_k 100 first, so passing
any of them after -- overrides it.

  --ot_diag_dir DIR          save singular values of L to DIR/{model}_seed{seed}.npz
                             (ot_diagnostics.py; no OT or KL diagnostics).
  --sv_at {step,checkpoint}  when to log singular values of L. step logs before every
                             attempted update, including skipped ones. checkpoint
                             (default) logs at update 0, after the first attempt, and
                             every 100 applied updates (more often for runs under 1,000
                             updates).

--sv_at only applies when --ot_diag_dir is set. If you pass --val_by loss, checkpoint
also logs on each validation-loss call.

Usage (from repo root):
  python experiments/rq1_rq2_shared/run_mmd.py --ot_diag_dir DIR -- \\
    --dataset ag_news --models word2vec ...
"""

import argparse
import os
import runpy
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))

import metric_learning  # noqa: E402  (before anything imports jax)
import mmd_objective  # noqa: E402
import ot_diagnostics  # noqa: E402

argv = sys.argv[1:]
own, fwd = (
    (argv[: argv.index("--")], argv[argv.index("--") + 1 :])
    if "--" in argv
    else (argv, [])
)
ap = argparse.ArgumentParser()
ap.add_argument("--ot_diag_dir", default=None)
ap.add_argument(
    "--sv_at",
    choices=["step", "checkpoint"],
    default="checkpoint",
    help="when to log singular values of L (see ot_diagnostics.install)",
)
args = ap.parse_args(own)

mmd_objective.patch(metric_learning)
if args.ot_diag_dir is not None:
    ot_diagnostics.install(
        metric_learning, args.ot_diag_dir, ot=False, sv_at=args.sv_at
    )

sys.argv = [
    "metric_learning_run.py",
    "--n_passes",
    "20",
    "--batch_size",
    "128",
    "--max_iter",
    "100",
    "--val_by",
    "precision",
    "--val_k",
    "100",
] + fwd
runpy.run_path(os.path.join(ROOT, "src", "metric_learning_run.py"), run_name="__main__")
