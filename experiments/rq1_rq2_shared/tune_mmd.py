"""
Tune lr and reg_lambda for the Gaussian-kernel loss (mmd_objective.py).

Takes the same arguments as tune.py, after --. Results go to outputs/tuning/mmd by
default. This loss doesn't use epsilon (the bandwidth is the median pairwise distance).

Usage (from repo root):
  python experiments/rq1_rq2_shared/tune_mmd.py -- --dataset ag_news ...
"""

import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))

import metric_learning  # noqa: E402  (the module object tune.py imports)
import mmd_objective  # noqa: E402

mmd_objective.patch(metric_learning)

# the lr x reg_lambda grid is small (77 points) and TPE resamples configs it has already run.
# seed is fixed at 0, so a repeat would return the same number; reuse it instead of retraining.
# per-process cache only, a resumed study retrains each config once
_inner_run_experiment = metric_learning.run_experiment
_run_cache = {}


def _run_experiment_cached(name, pooled, labels, d_in, **kwargs):
    skip = ("test_pooled", "test_labels")
    key = (
        name.split("[trial")[0],
        d_in,
        tuple(sorted((k, repr(v)) for k, v in kwargs.items() if k not in skip)),
    )
    if key in _run_cache:
        print(f"  [{name}] config already run in this study, reusing its result")
        return _run_cache[key]
    _run_cache[key] = _inner_run_experiment(name, pooled, labels, d_in, **kwargs)
    return _run_cache[key]


metric_learning.run_experiment = _run_experiment_cached

args = sys.argv[1:]
if args and args[0] == "--":
    args = args[1:]
sys.argv = [
    "tune.py",
    "--results_dir",
    "outputs/tuning/mmd",
    "--tune",
    "lr=logdig:5e-5:5e-3:1,2,5",
    "--tune",
    "reg_lambda=logdig:5e-5:5e-2:0,1,2,5",
] + args

runpy.run_path(os.path.join(HERE, "tune.py"), run_name="__main__")
