"""
Compute the AG News sweep validation mean-gap shares (group sweep_ag: 156 cells
eps{eps}_bs{bs}_d{d_out}, 5 models x 5 seeds each).

For projected batches Z_a and Z_b, let g = ||mean(Z_a) - mean(Z_b)||^2 and let S be
their Sinkhorn divergence, computed from the costs saved by val_couplings.py (no
Sinkhorn solves repeated). Within a run, g and S are averaged over comparisons of each
type (between or within) in a draw, then over draws. The run's share is 100 * mean(g) /
mean(S) (pct_ratio_of_means in per_run.csv). The thesis averages these shares over seeds
for each (model, bs, d_out, eps), then takes the median, minimum and maximum across
configurations. per_config.csv pools models and seeds within each cell; its pct column
is the pooled ratio, which averages g and S across runs before dividing.

Draws are rebuilt deterministically (same split and rng as val_couplings). Eps is
recomputed and compared with the stored eps_eff for every comparison (as a consistency
check, not proof that the batches match). Existing per-run output files get skipped,
except with --verify_only.

For GPU runs, set XLA_FLAGS before Python starts so it matches the stored value
(--xla_gpu_enable_triton_gemm=false for the sweep). For CPU checks use JAX_PLATFORMS=cpu
with --allow_cpu. When processing separate shards, give each a distinct --shard_tag and
run --aggregate_only once afterwards.
"""

import argparse
import os
import re
import shlex
import sys
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "experiments", "rq1_geometry"))

# importing vc (via mg) sets XLA_PYTHON_CLIENT_PREALLOCATE=false if unset; never touches
# XLA_FLAGS here bc this script doesn't accept --xla_no_triton_gemm
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import mean_gap_discussion_table as mg  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import val_couplings as vc  # noqa: E402

import metric_learning as ml  # noqa: E402

GROUP = "sweep_ag"
K = 4

_CELL_PATTERN = r"eps([0-9.]+)_bs(\d+)_d(\d+)$"  # same as vc._sweep_runs
_DEFAULT_SOURCE = "sweep_ag"
_DEFAULT_OUT_DIR = os.path.join("outputs", "rq3", "mean_gap")

_VERIFY_COLS = [
    "group",
    "cell",
    "eps",
    "bs",
    "d_out",
    "model",
    "seed",
    "passed",
    "eps_check_passed",
    "eps_max_rel",
    "n_bit_identical",
    "n_total_entries",
    "disc_min_shift_median_rel",
    "disc_max_shift_frac_pass",
    "gap_vs_cpu64_max_rel",
    "error",
]


def _parse_cell(cell):
    m = re.match(_CELL_PATTERN, cell)
    if m is None:
        raise ValueError(f"cell name {cell!r} does not match {_CELL_PATTERN}")
    return float(m.group(1)), int(m.group(2)), int(m.group(3))


def _default_cells(source_dir):
    return sorted(
        name
        for name in os.listdir(source_dir)
        if os.path.isdir(os.path.join(source_dir, name))
        and re.match(_CELL_PATTERN, name)
    )


def _per_run_path(out_dir, cell, model, seed):
    return os.path.join(out_dir, "per_run", cell, f"{model}_seed{seed}.npz")


def _decode(x):
    x = x.item()
    return x.decode() if isinstance(x, bytes) else x


def _check_xla_flags_early(source_dir, cells, models, seeds):
    """Exit with code 2 if XLA_FLAGS differs from the first source file found.

    Uses numpy only so it fails before embeddings are loaded or JAX initializes.
    """
    for cell in sorted(cells):
        for model in models:
            for seed in sorted(seeds):
                path = os.path.join(source_dir, cell, f"{model}_seed{seed}.npz")
                if not os.path.exists(path):
                    continue
                with np.load(path, allow_pickle=True) as stored:
                    xla_stored = _decode(stored["xla_flags"])
                xla_current = os.environ.get("XLA_FLAGS", "")
                if xla_current != xla_stored:
                    fix = (
                        f"export XLA_FLAGS={shlex.quote(xla_stored)}"
                        if xla_stored
                        else "unset XLA_FLAGS"
                    )
                    print(f"XLA_FLAGS mismatch with {path}:")
                    print(f"  current={xla_current!r}")
                    print(f"  stored ={xla_stored!r}")
                    print(f"  needed before python starts: {fix}")
                    sys.exit(2)
                return
    print(
        "no stored source file found for the requested runs; early XLA_FLAGS check skipped"
    )


def _sync_draw_idx_file(
    out_dir, model, seed, bs, draw_idx, train_npz_idx, N_c_val, R, write
):
    """Check the shared draw-index file if it exists, or write it when write is True.

    Returns its path relative to out_dir. Raises RuntimeError on mismatch.
    """
    rel = os.path.join("draw_idx", f"{model}_seed{seed}_bs{bs}.npz")
    path = os.path.join(out_dir, rel)
    idx32 = draw_idx.astype(np.int32)
    idx_train32 = train_npz_idx[draw_idx].astype(np.int32)

    if os.path.exists(path):
        with np.load(path) as old:
            same = np.array_equal(old["draw_idx"], idx32) and np.array_equal(
                old["draw_idx_train_npz"], idx_train32
            )
        if not same:
            raise RuntimeError(
                f"existing {path} differs from the reconstructed indices"
            )
    elif write:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        # shards with the same (model, seed, bs) race on this file; rename is atomic, content identical
        tmp = f"{path}.tmp{os.getpid()}.npz"  # must end in .npz or savez appends it
        np.savez(
            tmp,
            draw_idx=idx32,
            draw_idx_train_npz=idx_train32,
            N_c_val=N_c_val,
            n_draws=np.int64(R),
        )
        os.replace(tmp, path)
        print(f"  wrote {path}")
    return rel


def _process_run(
    pooled,
    labels,
    draws,
    draw_idx,
    eval_idx,
    train_idx,
    R,
    N_c_val,
    source_npz,
    train_dir,
    model,
    seed,
    epsilon,
    n,
    verify_only,
    allow_cpu,
    eps_tol,
):
    """Check one run's prebuilt draws against the stored results, then compute gaps.

    Raises RuntimeError if the identity check fails. Returns eps_check_passed=False and
    no gaps if the identity check passes but the eps check fails.
    """
    x_cls_all, x_draw_all, y_cls_all, y_draw_all = mg._cmp_indices(K)
    n_cmp = len(x_cls_all)

    with np.load(source_npz, allow_pickle=True) as stored:
        mg._run_identity_checks(
            pooled,
            labels,
            draws,
            draw_idx,
            stored,
            eval_idx,
            train_idx,
            epsilon,
            R,
            N_c_val,
            K,
            n,
            allow_cpu,
        )
        eps_stored = stored["eps_eff"].astype(np.float32)  # (R, n_cmp)
        costs64 = stored["costs"].astype(np.float64)  # (R, n_cmp, 3)

    # same file as vc._process_run
    L_np = np.load(
        os.path.join(train_dir, "saved_metrics", f"{model}_seed{seed}.npy")
    ).astype(np.float32)
    L_j = jnp.asarray(L_np)

    eps_new = np.zeros((R, n_cmp), dtype=np.float32)

    x_cls_j = jnp.asarray(x_cls_all)
    x_draw_j = jnp.asarray(x_draw_all)
    y_cls_j = jnp.asarray(y_cls_all)
    y_draw_j = jnp.asarray(y_draw_all)

    # pass 1: eps only, so nothing new is computed before the check passes
    for r in range(R):
        bank_r = jnp.asarray(draws[r], dtype=jnp.float32)
        eps_r = mg._eps_fn(L_j, bank_r, epsilon, x_cls_j, x_draw_j, y_cls_j, y_draw_j)
        jax.block_until_ready(eps_r)
        eps_new[r] = np.asarray(eps_r)
        del eps_r, bank_r

    eps_max_rel = float(
        np.max(np.abs(eps_new - eps_stored) / np.maximum(np.abs(eps_stored), 1e-12))
    )
    n_bit_id = int(np.sum(eps_new == eps_stored))
    n_total = R * n_cmp
    disc_min_shift_median, disc_max_shift_frac = mg._eps_discrimination(
        eps_new, eps_stored, R, eps_tol
    )

    eps_check_passed = eps_max_rel <= eps_tol

    gap_gpu = gap_cpu64 = None
    gap_vs_cpu64_max_rel = np.nan  # informational, not a gate
    if eps_check_passed and not verify_only:
        gap_gpu = np.zeros((R, n_cmp), dtype=np.float32)
        gap_cpu64 = np.zeros((R, n_cmp), dtype=np.float64)
        for r in range(R):
            bank_r = jnp.asarray(draws[r], dtype=jnp.float32)
            gap_r = mg._gap_fn(L_j, bank_r, x_cls_j, x_draw_j, y_cls_j, y_draw_j)
            jax.block_until_ready(gap_r)
            gap_gpu[r] = np.asarray(gap_r)
            del gap_r, bank_r

            # float64 cross-check; project-then-mean == mean-then-project bc L is linear
            mu64 = (
                draws[r].astype(np.float64).mean(axis=2)  # (K, 2, d)
                @ L_np.astype(np.float64).T
            )  # (K, 2, d_out)
            mu_a64 = mu64[x_cls_all, x_draw_all]  # (n_cmp, d_out)
            mu_b64 = mu64[y_cls_all, y_draw_all]
            gap_cpu64[r] = np.sum((mu_a64 - mu_b64) ** 2, axis=1)

        denom = np.maximum(np.abs(gap_cpu64), 1e-12)
        gap_vs_cpu64_max_rel = float(
            np.max(np.abs(gap_gpu.astype(np.float64) - gap_cpu64) / denom)
        )
        if gap_vs_cpu64_max_rel > 1e-3:
            print(
                f"  WARNING: GPU vs CPU64 gap max_rel={gap_vs_cpu64_max_rel:.3e} > 1e-3"
            )

    del L_j, x_cls_j, x_draw_j, y_cls_j, y_draw_j

    # from stored costs, never recomputed
    div = costs64[:, :, 0] - 0.5 * (costs64[:, :, 1] + costs64[:, :, 2])  # (R, n_cmp)

    return dict(
        eps_check_passed=eps_check_passed,
        comparison_names=np.array(vc._comparison_names(K)),
        eps_new=eps_new,
        eps_stored=eps_stored,
        eps_max_rel=np.float64(eps_max_rel),
        n_bit_identical=np.int64(n_bit_id),
        n_total_entries=np.int64(n_total),
        disc_min_shift_median_rel=np.float64(disc_min_shift_median),
        disc_max_shift_frac_pass=np.float64(disc_max_shift_frac),
        gap=gap_gpu,
        gap_cpu64=gap_cpu64,
        div=div,
        gap_vs_cpu64_max_rel=np.float64(gap_vs_cpu64_max_rel),
        xla_flags=np.bytes_(os.environ.get("XLA_FLAGS", "")),
        jax_version=np.bytes_(jax.__version__),
        source_npz=np.bytes_(source_npz),
    )


def _verify_row(cell, model, seed, **fields):
    eps, bs, d_out = _parse_cell(cell)
    return dict(
        group=GROUP,
        cell=cell,
        eps=eps,
        bs=bs,
        d_out=d_out,
        model=model,
        seed=seed,
        **fields,
    )


def _failed_row(cell, model, seed, error):
    return _verify_row(
        cell,
        model,
        seed,
        passed=False,
        eps_check_passed=None,
        eps_max_rel=np.nan,
        n_bit_identical=0,
        n_total_entries=0,
        disc_min_shift_median_rel=np.nan,
        disc_max_shift_frac_pass=np.nan,
        gap_vs_cpu64_max_rel=np.nan,
        error=error,
    )


def _aggregate(out_dir, cells, models, seeds):
    """Load per-run npz files and write per_run.csv and per_config.csv.

    Returns False if a run has no matching div in per_run_val.csv, or if a cell in the
    full grid doesn't have 25 runs.
    """
    ref_df = pd.read_csv(
        os.path.join("outputs", "rq1_geometry", "val_couplings", "per_run_val.csv"),
        dtype={"cell": str},
    )
    ref_df = ref_df[ref_df.group == GROUP]
    div_ref = {
        (c, m, int(s), k): float(v)
        for c, m, s, k, v in zip(
            ref_df.cell,
            ref_df.model,
            ref_df.seed,
            ref_df.kind,
            ref_df.sinkhorn_divergence_mean,
        )
    }

    is_between = np.array([nm.startswith("between") for nm in vc._comparison_names(K)])

    per_run_rows = []
    by_config = {}
    n_match = n_noref = 0

    # run order within a cell is model-outer/seed-inner, as in aggregate.py (matters at %.8g)
    for cell in sorted(cells):
        eps, bs, d_out = _parse_cell(cell)
        for model in models:
            for seed in sorted(seeds):
                path = _per_run_path(out_dir, cell, model, seed)
                if not os.path.exists(path):
                    continue
                with np.load(path, allow_pickle=True) as d:
                    gap_f64 = d["gap"].astype(np.float64)  # (R, n_cmp)
                    gap64 = d["gap_cpu64"].astype(np.float64)
                    div = d["div"].astype(np.float64)

                for kind, mask in [("between", is_between), ("within", ~is_between)]:
                    gm, dm, pct_rom, pct_moc, n_gt, n_np = mg._per_run_kind_stats(
                        gap_f64, div, mask
                    )
                    gm64 = mg._per_run_kind_stats(gap64, div, mask)[0]

                    tag = f"{cell} {model} seed{seed} {kind}"
                    ref = div_ref.get((cell, model, seed, kind))
                    if ref is None:
                        n_noref += 1
                        matches = False
                        print(f"  NO REFERENCE ROW in per_run_val.csv: {tag}")
                    else:
                        matches = f"{dm:.8g}" == f"{ref:.8g}"
                        if matches:
                            n_match += 1
                        else:
                            print(
                                f"  MISMATCH vs per_run_val.csv: {tag}: "
                                f"div_mean={dm:.8g} ref={ref:.8g}"
                            )

                    row = dict(
                        group=GROUP,
                        cell=cell,
                        eps=eps,
                        bs=bs,
                        d_out=d_out,
                        model=model,
                        seed=seed,
                        kind=kind,
                        n_draws=gap_f64.shape[0],
                        gap_mean=gm,
                        div_mean=dm,
                        pct_ratio_of_means=pct_rom,
                        pct_mean_of_cmp_ratios=pct_moc,
                        n_cmp_gap_gt_div=n_gt,
                        n_cmp_div_nonpos=n_np,
                        gap64_mean=gm64,
                        div_matches_per_run_val=matches,
                    )
                    per_run_rows.append(row)
                    by_config.setdefault((cell, kind), []).append(row)

    per_run_df = pd.DataFrame(per_run_rows)
    per_run_df.to_csv(
        os.path.join(out_dir, "per_run.csv"), index=False, float_format="%.8g"
    )
    print(f"Wrote per_run.csv ({len(per_run_df)} rows)")

    print(
        f"Per-run div matches per_run_val.csv: {n_match}/{len(per_run_rows)} "
        f"(no reference row: {n_noref})"
    )
    all_ok = n_match == len(per_run_rows)

    full_grid = set(models) == set(vc._MODELS) and set(seeds) == set(range(5))
    if full_grid:
        for cell in sorted(cells):
            n_runs = len(by_config.get((cell, "between"), []))
            if n_runs != 25:
                print(f"  INCOMPLETE: {cell}: expected 25 runs, got {n_runs}")
                all_ok = False

    def config_order(key):
        cell, kind = key
        return (*_parse_cell(cell), 0 if kind == "between" else 1)

    config_rows = []
    for cell, kind in sorted(by_config, key=config_order):
        run_list = by_config[(cell, kind)]
        eps, bs, d_out = _parse_cell(cell)

        gap_mean_agg = float(np.mean([r["gap_mean"] for r in run_list]))
        gap64_mean_agg = float(np.mean([r["gap64_mean"] for r in run_list]))
        div_mean_agg = float(np.mean([r["div_mean"] for r in run_list]))
        if div_mean_agg != 0.0:
            pct = 100.0 * gap_mean_agg / div_mean_agg
            pct_gap64 = 100.0 * gap64_mean_agg / div_mean_agg
        else:
            pct = pct_gap64 = np.nan

        pct_per_run = np.array([r["pct_ratio_of_means"] for r in run_list])
        pct_cmp_means = np.array([r["pct_mean_of_cmp_ratios"] for r in run_list])

        config_rows.append(
            dict(
                cell=cell,
                eps=eps,
                bs=bs,
                d_out=d_out,
                kind=kind,
                n_runs=len(run_list),
                gap_mean=gap_mean_agg,
                div_mean=div_mean_agg,
                pct=pct,
                pct_gap64=pct_gap64,
                pct_ratio_of_means_mean=float(np.mean(pct_per_run)),
                pct_ratio_of_means_min=float(np.min(pct_per_run)),
                pct_ratio_of_means_max=float(np.max(pct_per_run)),
                pct_mean_of_cmp_ratios_mean=float(np.mean(pct_cmp_means)),
                n_cmp_gap_gt_div=sum(r["n_cmp_gap_gt_div"] for r in run_list),
                n_cmp_div_nonpos=sum(r["n_cmp_div_nonpos"] for r in run_list),
                n_runs_div_match=sum(
                    bool(r["div_matches_per_run_val"]) for r in run_list
                ),
            )
        )

    config_df = pd.DataFrame(config_rows)
    config_df.to_csv(
        os.path.join(out_dir, "per_config.csv"), index=False, float_format="%.8g"
    )
    print(f"Wrote per_config.csv ({len(config_df)} rows)")
    return all_ok


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--cells",
        nargs="+",
        default=None,
        help="Sweep cells eps{eps}_bs{bs}_d{d_out} (default: every matching "
        "directory in the source folder).",
    )
    parser.add_argument("--models", nargs="+", default=vc._MODELS)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(5)))
    parser.add_argument("--out_dir", default=_DEFAULT_OUT_DIR)
    parser.add_argument(
        "--source",
        default=_DEFAULT_SOURCE,
        help=f"Validation coupling subfolder (default: {_DEFAULT_SOURCE}).",
    )
    parser.add_argument(
        "--verify_only",
        action="store_true",
        help="Check eps and identity; write the verify report; skip gap.",
    )
    parser.add_argument(
        "--aggregate_only",
        action="store_true",
        help="Aggregate from already-saved per-run npz files; skip GPU.",
    )
    parser.add_argument(
        "--allow_cpu",
        action="store_true",
        help="Allow CPU checks without matching the stored GPU XLA flags.",
    )
    parser.add_argument(
        "--eps_tol",
        type=float,
        default=mg._EPS_TOL,
        help=f"Max relative eps deviation from the stored values (default "
        f"{mg._EPS_TOL:g}). Any other value needs --allow_cpu; only for "
        f"the CPU smoke test.",
    )
    parser.add_argument(
        "--shard_tag",
        default=None,
        help="Write verify_report_{tag}.csv and skip the final aggregation "
        "(run --aggregate_only once afterwards).",
    )
    args = parser.parse_args()

    if args.eps_tol != mg._EPS_TOL and not args.allow_cpu:
        print(
            f"refusing --eps_tol={args.eps_tol!r}: only {mg._EPS_TOL!r} is accepted without "
            f"--allow_cpu (cpu arithmetic differs from the stored gpu eps; gpu runs must "
            f"reproduce it to {mg._EPS_TOL!r})"
        )
        sys.exit(2)

    source_dir = os.path.join("outputs", "rq1_geometry", "val_couplings", args.source)
    if args.cells is None:
        cells = _default_cells(source_dir)
    else:
        bad = [c for c in args.cells if not re.match(_CELL_PATTERN, c)]
        if bad:
            parser.error(f"cell names not matching {_CELL_PATTERN}: {bad}")
        cells = sorted(set(args.cells))

    if not args.allow_cpu and not args.aggregate_only:
        _check_xla_flags_early(source_dir, cells, args.models, args.seeds)

    os.makedirs(args.out_dir, exist_ok=True)

    if args.aggregate_only:
        ok = _aggregate(args.out_dir, cells, args.models, args.seeds)
        sys.exit(0 if ok else 1)

    cells_by_bs = {}
    for cell in cells:
        cells_by_bs.setdefault(_parse_cell(cell)[1], []).append(cell)

    verify_rows = []
    any_failed = False

    for model in args.models:
        pooled, labels, train_npz_idx = mg._load_embeddings_numpy(GROUP, model, K)

        for seed in sorted(args.seeds):
            train_idx, eval_idx = ml.stratified_split(
                labels, K, 0.1, seed
            )  # same call as vc._process_run

            # draws depend on (model, seed, bs) only, so one build serves every eps and d_out
            for bs in sorted(cells_by_bs):
                cells_bs = cells_by_bs[bs]
                if not args.verify_only and all(
                    os.path.exists(_per_run_path(args.out_dir, c, model, seed))
                    for c in cells_bs
                ):
                    print(
                        f"\n[skip] {model} seed{seed} bs{bs}: "
                        f"all {len(cells_bs)} per-run outputs exist"
                    )
                    continue
                print(f"\n=== {model} seed{seed} bs{bs}: {len(cells_bs)} cells ===")

                try:
                    draws, N_c_val, R = vc._build_val_draws(
                        pooled, labels, eval_idx, K, bs, seed
                    )
                    # independent of vc: same rng, but tracks indices instead of rows
                    draw_idx, N_c_val_chk, R_chk = mg._reconstruct_draw_indices(
                        labels, eval_idx, K, bs, seed
                    )
                    if R_chk != R or not np.array_equal(N_c_val_chk, N_c_val):
                        raise RuntimeError(
                            "draw_idx reconstruction R or N_c_val mismatch"
                        )
                    draw_idx_file = _sync_draw_idx_file(
                        args.out_dir,
                        model,
                        seed,
                        bs,
                        draw_idx,
                        train_npz_idx,
                        N_c_val,
                        R,
                        write=not args.verify_only,
                    )
                except Exception as exc:
                    print(f"  [FAIL] block preparation: {exc}")
                    traceback.print_exc()
                    any_failed = True
                    verify_rows.extend(
                        _failed_row(c, model, seed, f"block: {exc}") for c in cells_bs
                    )
                    sys.stdout.flush()
                    continue

                for cell in cells_bs:
                    _, _, _, epsilon, _, train_dir = next(
                        vc._sweep_runs(GROUP, [model], [cell], [seed])
                    )
                    print(f"\n--- {cell} {model} seed{seed} ---")

                    npz_path = _per_run_path(args.out_dir, cell, model, seed)
                    if not args.verify_only and os.path.exists(npz_path):
                        print(f"  [skip] already exists: {npz_path}")
                        continue

                    source_npz = os.path.join(
                        source_dir, cell, f"{model}_seed{seed}.npz"
                    )
                    try:
                        res = _process_run(
                            pooled,
                            labels,
                            draws,
                            draw_idx,
                            eval_idx,
                            train_idx,
                            R,
                            N_c_val,
                            source_npz,
                            train_dir,
                            model,
                            seed,
                            epsilon,
                            bs,
                            args.verify_only,
                            args.allow_cpu,
                            args.eps_tol,
                        )

                        eps_ok = bool(res["eps_check_passed"])
                        run_ok = eps_ok  # identity checks raise instead
                        if not eps_ok:
                            any_failed = True
                            print(
                                f"  eps check FAILED: max_rel={res['eps_max_rel']:.3e} "
                                f"> {args.eps_tol:g}"
                            )

                        gvr = float(res["gap_vs_cpu64_max_rel"])
                        gvr_str = (
                            f" gap_vs_cpu64={gvr:.2e}" if not np.isnan(gvr) else ""
                        )
                        print(
                            f"  eps_max_rel={res['eps_max_rel']:.2e} "
                            f"bit_id={res['n_bit_identical']}/{res['n_total_entries']} "
                            f"disc_min_shift_median={res['disc_min_shift_median_rel']:.3g} "
                            f"disc_max_shift_frac={res['disc_max_shift_frac_pass']:.3g}"
                            + gvr_str
                        )

                        verify_rows.append(
                            _verify_row(
                                cell,
                                model,
                                seed,
                                passed=run_ok,
                                eps_check_passed=eps_ok,
                                eps_max_rel=float(res["eps_max_rel"]),
                                n_bit_identical=int(res["n_bit_identical"]),
                                n_total_entries=int(res["n_total_entries"]),
                                disc_min_shift_median_rel=float(
                                    res["disc_min_shift_median_rel"]
                                ),
                                disc_max_shift_frac_pass=float(
                                    res["disc_max_shift_frac_pass"]
                                ),
                                gap_vs_cpu64_max_rel=gvr,
                                error="",
                            )
                        )

                        if not args.verify_only and run_ok:
                            os.makedirs(os.path.dirname(npz_path), exist_ok=True)
                            np.savez(
                                npz_path,
                                gap=res["gap"],
                                gap_cpu64=res["gap_cpu64"],
                                div=res["div"],
                                eps_new=res["eps_new"],
                                eps_stored=res["eps_stored"],
                                comparison_names=res["comparison_names"],
                                eps_max_rel=res["eps_max_rel"],
                                n_bit_identical=res["n_bit_identical"],
                                n_total_entries=res["n_total_entries"],
                                disc_min_shift_median_rel=res[
                                    "disc_min_shift_median_rel"
                                ],
                                disc_max_shift_frac_pass=res[
                                    "disc_max_shift_frac_pass"
                                ],
                                gap_vs_cpu64_max_rel=res["gap_vs_cpu64_max_rel"],
                                xla_flags=res["xla_flags"],
                                jax_version=res["jax_version"],
                                source_npz=res["source_npz"],
                                draw_idx_file=np.bytes_(
                                    draw_idx_file
                                ),  # relative to out_dir
                            )
                            print(f"  Saved to {npz_path}")

                    except Exception as exc:
                        print(f"  [FAIL] {exc}")
                        traceback.print_exc()
                        any_failed = True
                        verify_rows.append(_failed_row(cell, model, seed, str(exc)))

                    sys.stdout.flush()

                del draws, draw_idx

        del pooled, labels, train_npz_idx

    if verify_rows:
        name = (
            f"verify_report_{args.shard_tag}.csv"
            if args.shard_tag
            else "verify_report.csv"
        )
        vdf = pd.DataFrame(verify_rows, columns=_VERIFY_COLS)
        vdf.to_csv(os.path.join(args.out_dir, name), index=False, float_format="%.8g")
        print(f"\nWrote {name} ({len(vdf)} rows)")

    if args.verify_only:
        sys.exit(1 if any_failed else 0)

    if any_failed:
        print("Some runs failed; aggregation skipped.")
        sys.exit(1)

    if args.shard_tag:
        sys.exit(0)

    ok = _aggregate(args.out_dir, cells, args.models, args.seeds)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
