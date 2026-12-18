"""Optuna hyperparameter search for the OT metrics.

tune_mean.py and tune_mmd.py use this script to tune the kernel objectives.

Part of train.npz is set aside as a selection set (--selection_frac). The rest is split
into a training set and a validation set (--eval_frac). Every trial uses the same splits
and seed 0. test.npz is never used.

Each trial trains on the training set, keeps the checkpoint that did best on the
validation set, and is scored by its precision on the selection set. Trials that raise
SinkhornNotSinkhorning are pruned. There is no cross-validation, so the scores depend on
one split and one seed.

Each model and rank gets its own study. Running the same command again adds more trials
to the existing studies.

By default, the search covers lr, epsilon and reg_lambda. Using --tune replaces that
search space:

  --tune NAME=SPEC   search over NAME, where SPEC is one of:
    logsig:LO:HI[:K]       every value in [LO, HI] with K significant digits (default 2)
    logdig:LO:HI[:DIGITS]  every value in [LO, HI] with one significant digit, if that
                           digit is in DIGITS (default 1,2,...,9). Add 0 to DIGITS to
                           also try 0.0.
  --fix NAME=VALUE   set NAME to a constant

Anything else comes from its own flag (e.g. --n_passes) or from DEFAULTS.

Outputs in --results_dir, where tag is {dataset}_{model}_rank{rank}:
  {tag}.db                    the Optuna study
  {tag}_trials.csv            all trials. Tuned parameters are saved as positions in the
                              list of values being searched (e.g. epsilon_idx), not as
                              the values.
  {tag}_best.json             the best trial's score, tuned values and full config
  {dataset}_summary_best.csv  one row added per study

Example:
  python experiments/rq1_rq2_shared/tune.py --dataset ag_news --n_classes 4
"""
import argparse
import csv
import gc
import json
import os

# has to run before jax grabs the GPU; lets torch and jax share the device
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import numpy as np
import jax.numpy as jnp
import optuna
from sklearn.model_selection import train_test_split

import sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))

from metric_learning import (
    load_subset_pooled,
    run_experiment,
    resolve_precision_ks,
    validate_hyperparams,
    SinkhornNotSinkhorning,
)

# mirrors metric_learning_run.MODEL_REGISTRY; embeddings at embeddings/{dataset}/{dir}/{split}.npz
MODEL_REGISTRY = {
    "word2vec":  ("word2vec",         300),
    "glove":     ("glove",            300),
    "fasttext":  ("fasttext",         300),
    "mpnet":     ("all-mpnet-base-v2", 768),
    "bge":      ("bge-large-en-v1.5", 1024),
}

# searchable/fixable params. split settings excluded deliberately.
TUNABLE = {
    "lr": float, "epsilon": float,
    "reg_lambda": float, "within_floor": float,
    "max_iter": int,
    "batch_size": int, "n_passes": int,
    "val_by": str, "val_k": int, "val_repeats": int,
    "precision_at_k": lambda s: [int(x) for x in s.replace(",", " ").split()],
}

# same bounds as metric_learning.validate_hyperparams. checked in _cast (bad --fix fails
# at parse time) and _make_sampler (every decoded --tune grid point, not just --fix values)
_DOMAIN = {
    "lr": lambda v: v > 0,
    "epsilon": lambda v: v > 0,
    "reg_lambda": lambda v: v >= 0,
    "within_floor": lambda v: v >= 0,
    "max_iter": lambda v: v >= 1,
    "batch_size": lambda v: v >= 1,
    "n_passes": lambda v: v > 0,
    "val_by": lambda v: v in ("loss", "precision"),
    "val_k": lambda v: v >= 0,
    "val_repeats": lambda v: v >= 1,
    "precision_at_k": lambda v: all(k >= 0 for k in v),
}

# defaults for params not set by --tune, --fix or dedicated flags
DEFAULTS = dict(
    lr=0.01, epsilon=0.05,
    reg_lambda=0.01, within_floor=1e-6,
    max_iter=100,
    batch_size=128,
    val_by="precision", val_k=100, val_repeats=4,
    precision_at_k=[100],
)

SPLIT_SETTINGS = {"selection_frac", "eval_frac"}

N_STARTUP_TRIALS = 10


def _cast(name, val):
    if name in SPLIT_SETTINGS:
        raise SystemExit(
            f"'{name}' is a fixed split setting, not a tunable hyperparameter. "
            f"Use --{name} directly."
        )
    if name not in TUNABLE:
        raise SystemExit(f"Unknown parameter '{name}'. Valid: {sorted(TUNABLE)}")
    cast = TUNABLE[name](val)
    if not _DOMAIN[name](cast):
        raise SystemExit(f"--fix {name}={val}: out of domain for '{name}'.")
    return cast


def _jsonable(x):
    """Convert numpy scalars and tuples to plain Python types so json can save them."""
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        return float(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def _round_sig(x, k):
    """Round x to k significant digits (k-1 decimals in scientific notation)."""
    if x == 0:
        return 0.0
    from math import floor, log10
    return round(x, (k - 1) - int(floor(log10(abs(x)))))


_LOGSIG_MAX_GRID = 100_000


def _check_range(name, kind, lo, hi, k=None):
    if lo <= 0:
        raise SystemExit(f"--tune '{name}': {kind} range {lo}:{hi}: LO must be > 0.")
    if lo > hi:
        raise SystemExit(f"--tune '{name}': {kind} range {lo}:{hi}: LO must be <= HI.")
    if k is not None and k < 1:
        raise SystemExit(f"--tune '{name}': {kind} K must be >= 1, got {k}.")


def _split_spec(name, kind, rest, min_parts, max_parts):
    parts = rest.split(":")
    if not (min_parts <= len(parts) <= max_parts):
        need = f"{min_parts}" if min_parts == max_parts else f"{min_parts}-{max_parts}"
        raise SystemExit(
            f"--tune '{name}': {kind} spec needs {need} ':'-separated part(s) "
            f"(LO:HI[:...]), got {len(parts)} in '{rest}'.")
    return parts


def _to_float(name, kind, s):
    try:
        return float(s)
    except ValueError:
        raise SystemExit(f"--tune '{name}': {kind} spec has a non-numeric bound '{s}'.")


def _to_int(name, kind, s):
    try:
        return int(s)
    except ValueError:
        raise SystemExit(f"--tune '{name}': {kind} spec has a non-integer value '{s}'.")


def _check_domain_grid(name, kind, grid):
    """Stop if any grid value isn't allowed for this parameter (see _DOMAIN)."""
    domain = _DOMAIN.get(name)
    if domain is not None:
        bad = [v for v in grid if not domain(v)]
        if bad:
            raise SystemExit(f"--tune '{name}': {kind} grid contains out-of-domain value(s) "
                             f"{bad[:5]}{'...' if len(bad) > 5 else ''}.")


def _logsig_grid(lo, hi, k):
    """All values in [lo, hi] with k significant digits, in ascending order."""
    from math import floor, log10
    m_lo, m_hi = 10 ** (k - 1), 10 ** k - 1  # mantissa ints, e.g. 10..99 for k=2
    e_lo, e_hi = floor(log10(lo)), floor(log10(hi))
    predicted = (e_hi - e_lo + 1) * (m_hi - m_lo + 1)  # upper bound, no list built yet
    if predicted > _LOGSIG_MAX_GRID:
        raise SystemExit(
            f"logsig grid would have ~{predicted} values (k={k}, range {lo}:{hi}); "
            f"exceeds cap {_LOGSIG_MAX_GRID}. Lower k or narrow LO:HI.")
    vals = []
    for e in range(e_lo, e_hi + 1):
        scale = 10.0 ** (e - (k - 1))
        for m in range(m_lo, m_hi + 1):
            v = _round_sig(m * scale, k)  # clean float repr
            if lo <= v <= hi and (not vals or v != vals[-1]):
                vals.append(v)
    return vals


def _logdig_grid(lo, hi, digits):
    """All values in [lo, hi] with one significant digit, if that digit is in digits."""
    from math import floor, log10
    if lo <= 0:
        raise SystemExit(f"logdig range {lo}:{hi}: LO must be > 0.")
    e_lo, e_hi = floor(log10(lo)), floor(log10(hi))
    predicted = (e_hi - e_lo + 1) * len(digits)
    if predicted > _LOGSIG_MAX_GRID:
        raise SystemExit(
            f"logdig grid would have ~{predicted} values (digits={digits}, range {lo}:{hi}); "
            f"exceeds cap {_LOGSIG_MAX_GRID}. Narrow LO:HI or DIGITS.")
    vals = []
    for e in range(e_lo, e_hi + 1):
        scale = 10.0 ** e
        for d in digits:
            v = _round_sig(d * scale, 1)  # clean float repr
            if lo <= v <= hi and (not vals or v != vals[-1]):
                vals.append(v)
    return vals


def _make_sampler(name, spec):
    """Turn one --tune NAME=SPEC into (suggest, decode, recorded_key).

    suggest(trial) picks a position in the list of values, and decode(position) returns
    the value there. Optuna saves the position under recorded_key, which is {name}_idx.
    """
    kind, _, rest = spec.partition(":")
    if kind == "logsig":
        # K-sig-fig log grid (default K=2). tune the index so TPE keeps the ordering;
        # separate {name}_idx key avoids distribution conflicts on resume
        idx_key = f"{name}_idx"
        parts = _split_spec(name, kind, rest, 2, 3)
        lo, hi = _to_float(name, kind, parts[0]), _to_float(name, kind, parts[1])
        k = _to_int(name, kind, parts[2]) if len(parts) > 2 else 2
        _check_range(name, kind, lo, hi, k=k)
        caster = TUNABLE[name]
        grid = list(dict.fromkeys(caster(v) for v in _logsig_grid(lo, hi, k)))
        if not grid:
            raise SystemExit(f"--tune '{name}': logsig range {lo}:{hi} contains no "
                             f"{k}-significant-digit values.")
        _check_domain_grid(name, kind, grid)
        return (lambda t: t.suggest_int(idx_key, 0, len(grid) - 1)), (lambda i: grid[i]), idx_key
    if kind == "logdig":
        # 1-sig-fig log grid, index tuned same as logsig. 0 in DIGITS adds 0.0 (can't be a
        # leading digit, so unambiguous). {name}_idx avoids distribution conflicts
        idx_key = f"{name}_idx"
        parts = _split_spec(name, kind, rest, 2, 3)
        lo, hi = _to_float(name, kind, parts[0]), _to_float(name, kind, parts[1])
        _check_range(name, kind, lo, hi)
        if len(parts) > 2:
            raw = [_to_int(name, kind, d) for d in parts[2].split(",")]
        else:
            raw = list(range(1, 10))
        if any(d < 0 or d > 9 for d in raw):
            raise SystemExit(f"--tune '{name}': logdig DIGITS must be 0-9, got {parts[2]}.")
        include_zero = 0 in raw
        digits = sorted({d for d in raw if d != 0})
        if not digits:
            raise SystemExit(f"--tune '{name}': logdig DIGITS has no leading digits (1-9).")
        caster = TUNABLE[name]
        grid = list(dict.fromkeys(caster(v) for v in _logdig_grid(lo, hi, digits)))
        if include_zero:
            grid = list(dict.fromkeys([caster(0.0)] + grid))
        if not grid:
            raise SystemExit(f"--tune '{name}': logdig range {lo}:{hi} contains no "
                             f"values for digits {digits}.")
        _check_domain_grid(name, kind, grid)
        return (lambda t: t.suggest_int(idx_key, 0, len(grid) - 1)), (lambda i: grid[i]), idx_key
    raise SystemExit(
        f"Bad --tune spec '{spec}' for '{name}'. Use one of: "
        "logsig:LO:HI[:K] | logdig:LO:HI[:DIGITS]"
    )


def parse_search_space(tune_args, fix_args):
    search, fixed = {}, {}
    for item in tune_args:
        if "=" not in item:
            raise SystemExit(f"--tune '{item}': expected NAME=SPEC (no '=' found).")
        name, _, spec = item.partition("=")
        if name in SPLIT_SETTINGS:
            raise SystemExit(
                f"--tune {name}=... is not allowed: {name} is a fixed split "
                f"setting. Use --{name} directly."
            )
        if name not in TUNABLE:
            raise SystemExit(f"Unknown --tune parameter '{name}'. Valid: {sorted(TUNABLE)}")
        search[name] = _make_sampler(name, spec)
    for item in fix_args:
        if "=" not in item:
            raise SystemExit(f"--fix '{item}': expected NAME=VALUE (no '=' found).")
        name, _, val = item.partition("=")
        fixed[name] = _cast(name, val)
    dup = set(search) & set(fixed)
    if dup:
        raise SystemExit(f"Params appear in both --tune and --fix: {sorted(dup)}")
    return search, fixed


def decode_recorded(recorded, search_space):
    """Turn the positions Optuna saved (e.g. study.best_params) back into values."""
    return {pname: search_space[pname][1](recorded[search_space[pname][2]])
            for pname in search_space
            if search_space[pname][2] in recorded}


def _resolve_precision_tune_k(available_ks, precision_tune_k):
    """Return the k whose precision is used to score trials.

    If precision_tune_k is None, available_ks must contain only one k. Raises ValueError
    if it has more, or if precision_tune_k isn't in it.
    """
    if precision_tune_k is None:
        if len(available_ks) != 1:
            raise ValueError(
                f"--precision_tune_k is required when --precision_at_k lists more than "
                f"one k (got {sorted(available_ks)})")
        return next(iter(available_ks))
    if precision_tune_k not in available_ks:
        raise ValueError(
            f"--precision_tune_k {precision_tune_k} not in resolved precision_at_k "
            f"{sorted(available_ks)}")
    return precision_tune_k


def _pick_precision(results_after, precision_tune_k):
    pk = _resolve_precision_tune_k(results_after.keys(), precision_tune_k)
    return results_after[pk]


def build_objective(name, d_in, pool_np, lab_np, search_idx, selection_idx,
                    search_space, base_params, n_classes,
                    precision_tune_k=None,
                    param_sources=None):
    """Build the function Optuna calls for each trial.

    It trains on the search_idx rows of pool_np and returns the precision on the
    selection_idx rows. Trials that raise SinkhornNotSinkhorning are pruned.

    Each trial also saves its full config and where each setting came from: "default",
    "cli", "fixed", "derived" or "searched". param_sources has this for every setting
    that isn't searched.
    """
    train_emb = jnp.asarray(pool_np[search_idx])
    train_lab = jnp.asarray(lab_np[search_idx], dtype=jnp.int32)
    sel_emb = jnp.asarray(pool_np[selection_idx])
    sel_lab = jnp.asarray(lab_np[selection_idx], dtype=jnp.int32)

    def objective(trial):
        params = dict(base_params)
        for pname, (suggest, decode, _) in search_space.items():
            params[pname] = decode(suggest(trial))
        # catch bad searched/fixed values before a full training run, not deep inside
        # run_experiment (or worse, silently changing the problem, e.g. negative reg_lambda)
        validate_hyperparams(context=f"{name}[trial{trial.number}]", n_classes=n_classes, **params)
        # full resolved config, not just the searched subset, so it survives resuming
        # the study with different --fix/--tune flags
        trial.set_user_attr("resolved_config", _jsonable(params))
        trial.set_user_attr("param_sources", _jsonable(
            {**(param_sources or {}), **{p: "searched" for p in search_space}}))
        try:
            results_after, _ = run_experiment(
                f"{name}[trial{trial.number}]",
                train_emb, train_lab, d_in,
                n_classes=n_classes, seed=0,
                test_pooled=sel_emb, test_labels=sel_lab,
                save_run_data=False,
                **params,
            )
        except SinkhornNotSinkhorning as e:
            print(f"  [Trial {trial.number}] pruned: {e}")
            raise optuna.TrialPruned(str(e))
        return _pick_precision(results_after, precision_tune_k)

    return objective


def write_summary(rows, path):
    rows = [r for r in rows if r is not None]
    if not rows:
        return
    write_header = not os.path.exists(path) or os.path.getsize(path) == 0
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        if write_header:
            writer.writeheader()
        writer.writerows(rows)
    print(f"\n  Summary (best config per model/rank) appended to {path}")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="ag_news",
                    help="Dataset subdir under embeddings/.")
    ap.add_argument("--n_classes", type=int, default=4)
    ap.add_argument("--models", nargs="+", default=list(MODEL_REGISTRY),
                    choices=list(MODEL_REGISTRY),
                    help="One Optuna study is run per (model, rank) combo.")
    ap.add_argument("--rank", type=int, nargs="+", default=[64, 128, 0],
                    help="Projection output dimension(s) to test (d_out). One study is "
                         "run per model × rank combo. 0 = full rank.")
    ap.add_argument("--precision_tune_k", type=int, default=None,
                    help="Which k Optuna optimizes on when --precision_at_k lists more than "
                         "one k. Required in that case (no default); with a single "
                         "--precision_at_k value (including the k=0 R-precision sentinel), "
                         "that sole k is used automatically.")
    ap.add_argument("--precision_at_k", type=int, nargs="+", default=[100],
                    help="k value(s) for precision@k evaluation, reported per configuration "
                         "(multiple allowed, e.g. --precision_at_k 5 10 20). 0 = R-precision, "
                         "resolved against the SELECTION pool (self-excluded), not the full "
                         "pre-split train.npz -- see resolve_precision_ks in metric_learning.py.")
    ap.add_argument("--val_by", default="precision",
                    choices=["loss", "precision"],
                    help="Quantity monitored on the held-out validation split for logging "
                         "and best-L selection. See "
                         "run_experiment's val_by for details.")
    ap.add_argument("--val_k", type=int, default=100,
                    help="k used for the validation metric when --val_by is 'precision'. "
                         "0 = R-precision on the validation split. Unused otherwise.")
    ap.add_argument("--n_trials", type=int, default=100)
    ap.add_argument("--selection_frac", type=float, default=0.1,
                    help="Fraction of train.npz reserved as the fixed stratified "
                         "selection set used to score Optuna trials (default: 0.1). "
                         "This is one holdout, not cross-validation, and is not tunable.")
    ap.add_argument("--eval_frac", type=float, default=0.1,
                    help="Fraction of the search pool reserved internally by run_experiment "
                         "for training-time evaluation (default: 0.1). Not tunable.")
    ap.add_argument("--n_passes", type=int, default=20,
                    help="Training budget per trial, in passes over the search-pool train "
                         "split. Override via --fix/--tune n_passes.")
    ap.add_argument("--tune", action="append", default=[], metavar="NAME=SPEC",
                    help="Add a param to the search space (repeatable).")
    ap.add_argument("--fix", action="append", default=[], metavar="NAME=VALUE",
                    help="Pin a param to a constant (repeatable).")
    ap.add_argument("--results_dir", default="outputs/tuning/sinkhorn",
                    help="Directory for results/databases.")
    args = ap.parse_args()
    if not args.tune:
        args.tune = ["lr=logdig:5e-5:5e-3:1,2,5", "epsilon=logsig:1e-2:10:1",
                     "reg_lambda=logdig:5e-5:5e-2:0,1,2,5"]
    if not args.fix:
        args.fix = ["within_floor=1e-6", "batch_size=128", "max_iter=100"]
    if not 0 < args.selection_frac < 1:
        ap.error("--selection_frac must be between 0 and 1")
    if not 0 <= args.eval_frac < 1:
        ap.error("--eval_frac must be in [0, 1)")

    print(f"JAX devices: {__import__('jax').devices()}")

    combos = [(m, r) for m in args.models for r in args.rank]

    search_space, fixed = parse_search_space(args.tune, args.fix)

    os.makedirs(args.results_dir, exist_ok=True)

    base_params = dict(DEFAULTS)
    base_params["n_passes"] = args.n_passes
    base_params["eval_frac"] = args.eval_frac  # fixed split inside run_experiment
    base_params["precision_at_k"] = args.precision_at_k
    base_params["val_by"] = args.val_by
    base_params["val_k"] = args.val_k
    base_params.update(fixed)
    validate_hyperparams(context="tune.py base config", n_classes=args.n_classes, **base_params)

    # provenance: default/cli/fixed, same override order as base_params above.
    # "searched" gets added per trial in build_objective
    param_sources = {k: "default" for k in DEFAULTS}
    for k in ("n_passes", "eval_frac", "precision_at_k", "val_by", "val_k"):
        param_sources[k] = "cli"
    for k in fixed:
        param_sources[k] = "fixed"

    # k=0 resolves per pool, so precision_tune_k can't be validated here; deferred to build_objective

    print(f"  search space: { {k: t for k, t in [(a.split('=')[0], a) for a in args.tune]} }")
    print(f"  fixed: {fixed}")

    # group by model so embeddings load/free once per model
    model_to_ranks = {}
    for m, r in combos:
        model_to_ranks.setdefault(m, []).append(r)

    summary_rows = []
    for mname, ranks in model_to_ranks.items():
        dir_name, d_in = MODEL_REGISTRY[mname]
        train_path = f"embeddings/{args.dataset}/{dir_name}/train.npz"
        print(f"\n{'#' * 72}\n# Tuning {mname}  (d_in={d_in}, precision_at_k={args.precision_at_k}, ranks={ranks})\n{'#' * 72}")

        pooled, labels, _ = load_subset_pooled(
            train_path, n_per_class=None, n_classes=args.n_classes)
        pooled_np = np.asarray(pooled)
        labels_np = np.asarray(labels)

        # fixed single stratified holdout, not CV; fraction not tunable
        search_idx, selection_idx = train_test_split(
            np.arange(len(labels_np)), test_size=args.selection_frac,
            stratify=labels_np, random_state=100)
        print(f"  split from train.npz: pool={len(labels_np)}, single stratified holdout "
              f"(search={len(search_idx)}, selection={len(selection_idx)}, "
              f"selection_frac={args.selection_frac:.3f}, random_state=100); "
              f"search pool split into train/val inside run_experiment "
              f"(eval_frac={args.eval_frac})")

        # resolve k=0 against the selection pool, not the full pre-split pool, so k is
        # concrete and in bounds for this study
        model_params = dict(base_params)
        model_params["precision_at_k"] = resolve_precision_ks(
            base_params["precision_at_k"], labels_np[selection_idx], args.n_classes,
            same_set=True)

        del pooled, labels
        gc.collect()

        for rank_L in ranks:
            tag = f"{args.dataset}_{mname}_rank{rank_L}"
            print(f"\n{'=' * 60}\n  {mname}  rank_L={rank_L}  tag={tag}\n{'=' * 60}")

            rank_params = dict(model_params)
            rank_params["d_out"] = rank_L
            rank_param_sources = dict(param_sources)
            rank_param_sources["d_out"] = "derived"  # set by the rank loop, not via cli/--tune/--fix

            objective = build_objective(
                mname, d_in, pooled_np, labels_np, search_idx, selection_idx,
                search_space, rank_params, args.n_classes,
                precision_tune_k=args.precision_tune_k,
                param_sources=rank_param_sources)

            study = optuna.create_study(
                direction="maximize",
                study_name=tag,
                storage=f"sqlite:///{os.path.join(args.results_dir, f'{tag}.db')}",
                load_if_exists=True,
                sampler=optuna.samplers.TPESampler(n_startup_trials=N_STARTUP_TRIALS, seed=0, multivariate=True),
                pruner=optuna.pruners.NopPruner()) # only SinkhornNotSinkhorning prunes
            study.optimize(objective, n_trials=args.n_trials)

            best_value = study.best_value
            best_trial = study.best_trial
            best_recorded = study.best_params  # recorded_key values, may be suffixed (e.g. epsilon_idx)
            best_params = decode_recorded(best_recorded, search_space)
            resolved_config = best_trial.user_attrs["resolved_config"]
            resolved_sources = best_trial.user_attrs.get("param_sources", {})
            resolved_config_source = "trial_user_attr"
            print(f"\n  [{tag}] best selection precision = {best_value:.4f}")
            print(f"  [{tag}] best params = {best_params}")

            study.trials_dataframe().to_csv(
                os.path.join(args.results_dir, f"{tag}_trials.csv"), index=False)

            pk = _resolve_precision_tune_k(rank_params["precision_at_k"], args.precision_tune_k)
            summary_rows.append(dict(
                model=mname, rank_L=rank_L, eval_tune=f"precision@{pk}",
                selection_value=float(best_value),
                best_params=json.dumps(best_params),
                resolved_config=json.dumps(resolved_config),
            ))

            with open(os.path.join(args.results_dir, f"{tag}_best.json"), "w") as f:
                json.dump({"model": mname, "rank_L": rank_L,
                           "precision_at_k": rank_params["precision_at_k"],
                           "precision_tune_k": args.precision_tune_k,
                           "selection_frac": args.selection_frac,
                           "eval_frac": args.eval_frac,
                           "best_selection_value": float(best_value),
                           "best_params": best_params,
                           "best_params_recorded": best_recorded,
                           "best_trial_number": best_trial.number,
                           "resolved_config": resolved_config,
                           "param_sources": resolved_sources,
                           "resolved_config_source": resolved_config_source,
                           "n_trials": len(study.trials)}, f, indent=2)

        del pooled_np, labels_np
        gc.collect()

    if summary_rows:
        write_summary(summary_rows,
                      os.path.join(args.results_dir, f"{args.dataset}_summary_best.csv"))


if __name__ == "__main__":
    main()
