"""
Run src/metric_learning_run.py with the Sinkhorn or linear-kernel loss.

Pass metric_learning_run.py arguments after --. This script passes --n_passes 20,
--batch_size 128, --max_iter 100, --val_by precision and --val_k 100 first, so passing
any of them after -- overrides it.

  --objective {sinkhorn,mean}  sinkhorn (default) uses the Sinkhorn loss; mean uses the
                               linear-kernel loss (mean_objective.py).
  --ot_diag_dir DIR            save training diagnostics to DIR/{model}_seed{seed}.npz
                               (ot_diagnostics.py): singular values of L for both
                               objectives, plus regularized OT costs, coupling KL
                               divergences and resolved epsilons for sinkhorn.
  --sv_at {step,checkpoint}    when to log singular values of L. step logs before every
                               attempted update, including skipped ones. checkpoint
                               (default) logs at update 0, after the first attempt, and
                               every 100 applied updates (more often for runs under
                               1,000 updates).
  --ot_at {step,checkpoint}    same schedule for the Sinkhorn diagnostics (ignored for
                               mean). step uses each attempt's sampled batches;
                               checkpoint (default) uses the same training batches every
                               time (all between- and within-class pairs).

--sv_at and --ot_at only apply when --ot_diag_dir is set. If you pass --val_by loss,
checkpoint also logs on each validation-loss call.

Usage (from repo root):
  python experiments/rq1_rq2_shared/run.py --objective mean --ot_diag_dir DIR -- \\
    --dataset ag_news --models word2vec ...
"""

import argparse
import os
import runpy
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))

import mean_objective  # noqa: E402
import metric_learning  # noqa: E402  (before anything imports jax)
import ot_diagnostics  # noqa: E402

argv = sys.argv[1:]
own, fwd = (
    (argv[: argv.index("--")], argv[argv.index("--") + 1 :])
    if "--" in argv
    else (argv, [])
)
ap = argparse.ArgumentParser()
ap.add_argument("--objective", choices=["sinkhorn", "mean"], default="sinkhorn")
ap.add_argument("--ot_diag_dir", default=None)
ap.add_argument(
    "--sv_at",
    choices=["step", "checkpoint"],
    default="checkpoint",
    help="when to log singular values of L (see ot_diagnostics.install)",
)
ap.add_argument(
    "--ot_at",
    choices=["step", "checkpoint"],
    default="checkpoint",
    help="when to log OT_eps/KL (see ot_diagnostics.py)",
)
args = ap.parse_args(own)

if args.objective == "mean":
    mean_objective.patch(metric_learning)
if args.ot_diag_dir is not None:
    ot_diagnostics.install(
        metric_learning,
        args.ot_diag_dir,
        ot=(args.objective == "sinkhorn"),
        sv_at=args.sv_at,
        ot_at=args.ot_at,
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
