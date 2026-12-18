"""
Compute the RQ1 validation mean-gap shares.

For projected batches Z_a and Z_b, let g = ||mean(Z_a) - mean(Z_b)||^2 and let S be
their Sinkhorn divergence. Within a run, g and S are averaged over comparisons of each
type (between or within) in a draw, then over draws. The run's share is 100 * mean(g) /
mean(S) (pct_ratio_of_means). The mean-gap share in the thesis is the average of these
shares across runs (pct_ratio_of_means_mean). The pct column is the pooled ratio, which
averages g and S across runs before dividing.

Draws are rebuilt deterministically (same split and rng as val_couplings). Eps is
recomputed and compared with the stored eps_eff for every comparison (as a consistency
check, not proof that the batches match). Existing per-run output files get skipped,
except with --verify_only.

XLA_FLAGS *must* match the stored value for GPU runs!!! For CPU checks use
JAX_PLATFORMS=cpu with --allow_cpu.
"""

import argparse
import os
import sys
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))

# importing vc sets XLA_PYTHON_CLIENT_PREALLOCATE=false if unset; it only touches
# XLA_FLAGS if --xla_no_triton_gemm is in sys.argv, which this script doesn't accept
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import val_couplings as vc  # noqa: E402

import metric_learning as ml  # noqa: E402

_DEFAULT_SOURCE_AG = "rq1_ag"
_DEFAULT_SOURCE_DB = "rq1_db"

_DEFAULT_OUT_DIR = os.path.join("outputs", "rq1_geometry", "mean_gap")

_EPS_TOL = 1e-5


def _cmp_indices(K):
    """Return (x_cls, x_draw, y_cls, y_draw) int32 arrays of shape (n_cmp,).

    comparison order matches vc._bank_draw_diag:
      between draw 0: i<j pairs using draw 0 for both sides
      between draw 1: i<j pairs using draw 1 for both sides
      within c: draw 0 vs draw 1 for each class c
    """
    pi = np.array([i for i in range(K) for j in range(i + 1, K)], dtype=np.int32)
    pj = np.array([j for i in range(K) for j in range(i + 1, K)], dtype=np.int32)
    n_bp = len(pi)
    x_cls = np.concatenate([pi, pi, np.arange(K, dtype=np.int32)])
    x_draw = np.concatenate(
        [np.zeros(n_bp, np.int32), np.ones(n_bp, np.int32), np.zeros(K, np.int32)]
    )
    y_cls = np.concatenate([pj, pj, np.arange(K, dtype=np.int32)])
    y_draw = np.concatenate(
        [np.zeros(n_bp, np.int32), np.ones(n_bp, np.int32), np.ones(K, np.int32)]
    )
    return x_cls, x_draw, y_cls, y_draw


@jax.jit
def _eps_fn(L, bank, epsilon, x_cls, x_draw, y_cls, y_draw):
    """Effective epsilon for all comparisons of one draw, in a single vmap as in
    vc._bank_draw_diag.

    x_cls, x_draw, y_cls, y_draw: (n_cmp,) int32 arrays. Returns (n_cmp,) float32.
    """
    proj = bank @ L.T  # (K, 2, n, d_out)
    xs = proj[x_cls, x_draw]  # (n_cmp, n, d_out)
    ys = proj[y_cls, y_draw]
    return jax.vmap(lambda x, y: ml._resolve_eps(x, y, epsilon))(xs, ys)


@jax.jit
def _gap_fn(L, bank, x_cls_all, x_draw_all, y_cls_all, y_draw_all):
    """Squared batch-mean gap for all n_cmp comparisons.  Returns (n_cmp,) float32."""
    proj = bank @ L.T  # (K, 2, n, d_out)
    mu = proj.mean(axis=2)  # (K, 2, d_out)
    mu_a = mu[x_cls_all, x_draw_all]  # (n_cmp, d_out)
    mu_b = mu[y_cls_all, y_draw_all]
    return jnp.sum((mu_a - mu_b) ** 2, axis=-1).astype(jnp.float32)


def _load_embeddings_numpy(group, model, K):
    """Load train.npz for (group, model) using numpy only (train set never goes on the
    GPU).

    Returns (pooled, labels, train_npz_idx). Rows of pooled (embeddings) and labels are
    grouped by class: all of class 0, then class 1, and so on, in the same order as
    ml.load_subset_pooled with n_per_class=None. Row i came from row train_npz_idx[i] of
    train.npz.
    """
    ds_dir = "ag_news" if "ag" in group else "dbpedia_14"
    path = os.path.join("embeddings", ds_dir, vc._MODEL_DIR[model], "train.npz")
    data = np.load(path)
    pooled_all = data["pooled"]
    labels_all = data["labels"]
    train_npz_idx = np.concatenate([np.where(labels_all == c)[0] for c in range(K)])
    pooled = pooled_all[train_npz_idx].astype(np.float32)
    labels = labels_all[train_npz_idx].astype(np.int32)
    del pooled_all
    return pooled, labels, train_npz_idx


def _reconstruct_draw_indices(labels, eval_idx, K, n, seed):
    """Find which docs vc._build_val_draws picked (rng seed and calls have to match the
    function or the docs will be different).

    Returns (draw_idx, N_c_val, R):
      draw_idx: (R, K, 2, n) int64 indices into class-sorted pooled, not train.npz
      N_c_val:  (K,) int64 val-doc counts
      R:        number of draws
    """
    rng = np.random.default_rng(seed + 3000)
    val_lab = labels[eval_idx]
    per_class_idx = []
    for c in range(K):
        idx_c = np.where(val_lab == c)[0]  # positions in eval_idx
        perm = rng.permutation(len(idx_c))
        per_class_idx.append(eval_idx[idx_c[perm]])

    N_c_val = np.array([len(x) for x in per_class_idx], dtype=np.int64)
    R = int(np.floor(N_c_val.min() / (2 * n)))
    if R == 0:
        raise ValueError(
            f"not enough val docs for a draw: min N_c={N_c_val.min()}, n={n}"
        )

    draw_idx = np.empty((R, K, 2, n), dtype=np.int64)
    for r in range(R):
        for c in range(K):
            draw_idx[r, c, 0, :] = per_class_idx[c][r * 2 * n : r * 2 * n + n]
            draw_idx[r, c, 1, :] = per_class_idx[c][r * 2 * n + n : (r + 1) * 2 * n]
    return draw_idx, N_c_val, R


def _run_identity_checks(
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
):
    """Check metadata, XLA flags and draw indices. Raises RuntimeError on failure."""
    cnames_expected = vc._comparison_names(K)
    stored_cnames = [str(x) for x in stored["comparison_names"]]

    if R != int(stored["n_draws"]):
        raise RuntimeError(f"R={R} != stored n_draws={int(stored['n_draws'])}")
    if not np.array_equal(N_c_val, stored["N_c_val"].astype(np.int64)):
        raise RuntimeError(f"N_c_val mismatch: {N_c_val} vs {stored['N_c_val']}")
    if int(stored["batch_size"]) != n:
        raise RuntimeError(f"stored batch_size={int(stored['batch_size'])} != {n}")
    if stored_cnames != cnames_expected:
        raise RuntimeError("comparison_names mismatch")
    if np.float32(epsilon) != stored["epsilon"].item():
        raise RuntimeError(
            f"epsilon mismatch: np.float32({epsilon})={np.float32(epsilon)!r} "
            f"!= stored={stored['epsilon'].item()!r}"
        )
    solver_stored = stored["solver"].item()
    if isinstance(solver_stored, bytes):
        solver_stored = solver_stored.decode()
    if solver_stored != "loss_solver":
        raise RuntimeError(f"stored solver={solver_stored!r} != 'loss_solver'")

    # gpu only, cpu will always be different
    if not allow_cpu:
        xla_stored = stored["xla_flags"].item()
        if isinstance(xla_stored, bytes):
            xla_stored = xla_stored.decode()
        xla_current = os.environ.get("XLA_FLAGS", "")
        if xla_current != xla_stored:
            raise RuntimeError(
                f"XLA_FLAGS mismatch: current={xla_current!r} stored={xla_stored!r}"
            )

    for r in range(R):
        if not np.array_equal(pooled[draw_idx[r]], draws[r]):
            raise RuntimeError(
                f"draw[{r}] bitwise mismatch: draw_idx reconstruction wrong"
            )

    flat = draw_idx.ravel()
    if not np.all(np.isin(flat, eval_idx)):
        raise RuntimeError("some draw_idx not in eval_idx")
    if np.any(np.isin(flat, train_idx)):
        raise RuntimeError("some draw_idx in train_idx")
    if len(np.unique(flat)) != R * K * 2 * n:
        raise RuntimeError("draw_idx contains duplicates")
    for r in range(R):
        for c in range(K):
            for s in range(2):
                if not np.all(labels[draw_idx[r, c, s, :]] == c):
                    raise RuntimeError(f"label mismatch at r={r} c={c} s={s}")


def _eps_discrimination(eps_new, eps_stored, R, eps_tol):
    """Test whether the eps check can catch mismatched draws.

    Compares eps_new with the stored eps of other draws. Returns (min_shift_median_rel,
    max_shift_frac_pass), or nans if R <= 1. It can if the first is large and the second
    is small.
    """
    if R <= 1:
        return np.nan, np.nan
    shift_medians = []
    shift_fracs = []
    for s in range(1, R):
        eps_shifted = np.roll(eps_stored, s, axis=0)  # stored eps of a different draw
        rel = np.abs(eps_new - eps_shifted) / np.maximum(np.abs(eps_shifted), 1e-12)
        shift_medians.append(float(np.median(rel)))
        shift_fracs.append(float(np.mean(rel <= eps_tol)))
    return float(np.min(shift_medians)), float(np.max(shift_fracs))


def _process_run(
    pooled,
    labels,
    train_npz_idx,
    source_dir,
    train_dir,
    group,
    rank,
    model,
    seed,
    epsilon,
    K,
    n,
    verify_only,
    allow_cpu,
    eps_tol,
):
    """Check one run's draws against the stored results, then compute gaps.

    Raises RuntimeError if check fails. Returns eps_check_passed=False and no gaps if
    identity check passes but eps check fails.
    """
    x_cls_all, x_draw_all, y_cls_all, y_draw_all = _cmp_indices(K)
    n_cmp = len(x_cls_all)

    source_npz = os.path.join(source_dir, f"d_out{rank}", f"{model}_seed{seed}.npz")
    stored = np.load(source_npz, allow_pickle=True)

    train_idx, eval_idx = ml.stratified_split(
        labels, K, 0.1, seed
    )  # same call as vc._process_run

    draws, N_c_val, R = vc._build_val_draws(pooled, labels, eval_idx, K, n, seed)

    # independent of vc: same rng, but tracks indices instead of rows
    draw_idx, N_c_val_chk, R_chk = _reconstruct_draw_indices(
        labels, eval_idx, K, n, seed
    )
    if R_chk != R or not np.array_equal(N_c_val_chk, N_c_val):
        raise RuntimeError("draw_idx reconstruction R or N_c_val mismatch")

    _run_identity_checks(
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

    # same file as vc._process_run
    L_np = np.load(
        os.path.join(train_dir, "saved_metrics", f"{model}_seed{seed}.npy")
    ).astype(np.float32)
    L_j = jnp.asarray(L_np)

    eps_stored = stored["eps_eff"].astype(np.float32)  # (R, n_cmp)
    eps_new = np.zeros((R, n_cmp), dtype=np.float32)

    x_cls_j = jnp.asarray(x_cls_all)
    x_draw_j = jnp.asarray(x_draw_all)
    y_cls_j = jnp.asarray(y_cls_all)
    y_draw_j = jnp.asarray(y_draw_all)

    # pass 1: eps only, so nothing new is computed before the check passes
    for r in range(R):
        bank_r = jnp.asarray(draws[r], dtype=jnp.float32)
        eps_r = _eps_fn(L_j, bank_r, epsilon, x_cls_j, x_draw_j, y_cls_j, y_draw_j)
        jax.block_until_ready(eps_r)
        eps_new[r] = np.asarray(eps_r)
        del eps_r, bank_r

    eps_max_rel = float(
        np.max(np.abs(eps_new - eps_stored) / np.maximum(np.abs(eps_stored), 1e-12))
    )
    n_bit_id = int(np.sum(eps_new == eps_stored))
    n_total = R * n_cmp
    disc_min_shift_median, disc_max_shift_frac = _eps_discrimination(
        eps_new, eps_stored, R, eps_tol
    )

    eps_check_passed = eps_max_rel <= eps_tol

    # pass 2: gap, only once the recomputed eps agrees w the stored values
    gap_gpu = gap_cpu64 = None
    gap_vs_cpu64_max_rel = np.nan  # informational, not a gate
    if eps_check_passed and not verify_only:
        gap_gpu = np.zeros((R, n_cmp), dtype=np.float32)
        gap_cpu64 = np.zeros((R, n_cmp), dtype=np.float64)
        for r in range(R):
            bank_r = jnp.asarray(draws[r], dtype=jnp.float32)
            gap_r = _gap_fn(L_j, bank_r, x_cls_j, x_draw_j, y_cls_j, y_draw_j)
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

    # divergences from stored costs (never recomputed)
    costs64 = stored["costs"].astype(np.float64)  # (R, n_cmp, 3)
    div = costs64[:, :, 0] - 0.5 * (costs64[:, :, 1] + costs64[:, :, 2])  # (R, n_cmp)

    return dict(
        eps_check_passed=eps_check_passed,
        draw_idx=draw_idx.astype(np.int32),
        draw_idx_train_npz=train_npz_idx[draw_idx].astype(np.int32),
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


def _per_run_kind_stats(gap_f64, div, mask):
    """Gap and divergence stats for one run. Called twice per run:

      mask = is_between:  keeps the between-class comparisons
      mask = ~is_between: keeps the within-class comparisons

    gap_mean and div_mean average over the comparisons in each draw, then over draws
    (like aggregate.py).
    """
    g = gap_f64[:, mask]  # (R, n_kind)
    d = div[:, mask]
    gap_mean = float(g.mean(axis=1).mean())
    div_mean = float(d.mean(axis=1).mean())
    pct_ratio_of_means = 100.0 * gap_mean / div_mean if div_mean != 0.0 else np.nan
    safe_d = np.where(d != 0.0, d, np.nan)
    pct_mean_of_cmp_ratios = float(np.nanmean(100.0 * g / safe_d))
    n_cmp_gap_gt_div = int(np.sum(g > d))
    n_cmp_div_nonpos = int(np.sum(d <= 0))
    return (
        gap_mean,
        div_mean,
        pct_ratio_of_means,
        pct_mean_of_cmp_ratios,
        n_cmp_gap_gt_div,
        n_cmp_div_nonpos,
    )


def _aggregate(out_dir, groups, models, ranks, seeds):
    """Load per-run npz files and write per_run.csv and mean_gap_table.csv.

    Returns False if a run has no matching div in per_run_val.csv, a 25-run average
    differs from rq1_table.csv, or a cell in the full grid doesn't have 25 runs.
    """
    rq1_ref = pd.read_csv(
        os.path.join("outputs", "rq1_geometry", "val_couplings", "rq1_table.csv")
    )
    per_run_ref = pd.read_csv(
        os.path.join("outputs", "rq1_geometry", "val_couplings", "per_run_val.csv")
    )

    per_run_rows = []
    # run order within a cell is model-outer/seed-inner, as in aggregate.py (matters at
    # %.8g)
    agg_cells = {}

    for group in groups:
        K = 4 if "ag" in group else 14
        dataset = "ag" if "ag" in group else "db"
        cnames = vc._comparison_names(K)
        is_between = np.array([nm.startswith("between") for nm in cnames])

        for rank in sorted(ranks):
            for model in models:
                for seed in sorted(seeds):
                    npz_path = os.path.join(
                        out_dir,
                        "per_run",
                        group,
                        f"d_out{rank}",
                        f"{model}_seed{seed}.npz",
                    )
                    if not os.path.exists(npz_path):
                        continue
                    d = np.load(npz_path, allow_pickle=True)
                    gap_f64 = d["gap"].astype(np.float64)  # (R, n_cmp)
                    div = d["div"].astype(np.float64)  # (R, n_cmp)

                    for kind, mask in [
                        ("between", is_between),
                        ("within", ~is_between),
                    ]:
                        gm, dm, pct_rom, pct_moc, n_gt, n_np = _per_run_kind_stats(
                            gap_f64, div, mask
                        )
                        row = dict(
                            group=group,
                            dataset=dataset,
                            rank=rank,
                            model=model,
                            seed=seed,
                            kind=kind,
                            gap_mean=gm,
                            div_mean=dm,
                            pct_ratio_of_means=pct_rom,
                            pct_mean_of_cmp_ratios=pct_moc,
                            n_cmp_gap_gt_div=n_gt,
                            n_cmp_div_nonpos=n_np,
                        )
                        per_run_rows.append(row)
                        cell_key = (dataset, rank, kind)
                        agg_cells.setdefault(cell_key, []).append(
                            dict(
                                gap_mean=gm,
                                div_mean=dm,
                                pct_ratio_of_means=pct_rom,
                                pct_mean_of_cmp_ratios=pct_moc,
                                n_cmp_gap_gt_div=n_gt,
                                n_cmp_div_nonpos=n_np,
                            )
                        )

    per_run_df = pd.DataFrame(per_run_rows)
    per_run_df.to_csv(
        os.path.join(out_dir, "per_run.csv"), index=False, float_format="%.8g"
    )
    print(f"Wrote per_run.csv ({len(per_run_df)} rows)")

    all_ok = True

    n_pr_match = n_pr_noref = 0
    for row in per_run_rows:
        tag = f"{row['group']} rank={row['rank']} {row['model']} seed{row['seed']} {row['kind']}"
        ref = per_run_ref[
            (per_run_ref.group == row["group"])
            & (per_run_ref["rank"] == row["rank"])
            & (per_run_ref.model == row["model"])
            & (per_run_ref.seed == row["seed"])
            & (per_run_ref.kind == row["kind"])
        ]
        if ref.empty:
            n_pr_noref += 1
            print(f"  NO REFERENCE ROW in per_run_val.csv: {tag}")
            continue
        our = row["div_mean"]
        ref_v = float(ref.iloc[0]["sinkhorn_divergence_mean"])
        if f"{our:.8g}" == f"{ref_v:.8g}":
            n_pr_match += 1
        else:
            print(
                f"  MISMATCH vs per_run_val.csv: {tag}: div_mean={our:.8g} ref={ref_v:.8g}"
            )
    print(
        f"Per-run div matches per_run_val.csv: {n_pr_match}/{len(per_run_rows)} "
        f"(no reference row: {n_pr_noref})"
    )
    if n_pr_match != len(per_run_rows):
        all_ok = False

    full_grid = set(models) == set(vc._MODELS) and set(seeds) == set(range(5))
    if full_grid:
        for group in groups:
            dataset = "ag" if "ag" in group else "db"
            for rank in sorted(ranks):
                for kind in ("between", "within"):
                    n_runs = len(agg_cells.get((dataset, rank, kind), []))
                    if n_runs != 25:
                        print(
                            f"  INCOMPLETE: {dataset} rank={rank} {kind}: "
                            f"expected 25 runs, got {n_runs}"
                        )
                        all_ok = False

    table_rows = []
    for (dataset, rank, kind), run_list in sorted(agg_cells.items()):
        n_runs = len(run_list)

        gap_means = np.array([r["gap_mean"] for r in run_list])
        div_means = np.array([r["div_mean"] for r in run_list])
        gap_mean_agg = float(np.mean(gap_means))
        div_mean_agg = float(np.mean(div_means))
        pct = 100.0 * gap_mean_agg / div_mean_agg if div_mean_agg != 0.0 else np.nan

        pct_per_run = np.array([r["pct_ratio_of_means"] for r in run_list])
        pct_cmp_means = np.array([r["pct_mean_of_cmp_ratios"] for r in run_list])
        n_gt = sum(r["n_cmp_gap_gt_div"] for r in run_list)
        n_nonp = sum(r["n_cmp_div_nonpos"] for r in run_list)

        # rq1_table.csv cells are means over 25 runs, so only comparable with all 25
        ref_rows = rq1_ref[
            (rq1_ref.dataset == dataset)
            & (rq1_ref["rank"] == rank)
            & (rq1_ref.kind == kind)
        ]
        div_matches = None
        if not ref_rows.empty and n_runs == 25:
            ref_div = float(ref_rows.iloc[0]["val_sinkhorn_divergence_mean"])
            div_matches = f"{div_mean_agg:.8g}" == f"{ref_div:.8g}"
            if not div_matches:
                print(
                    f"  MISMATCH: {dataset} rank={rank} {kind}: "
                    f"div_mean_agg={div_mean_agg:.8g} ref={ref_div:.8g}"
                )
                all_ok = False

        table_rows.append(
            dict(
                dataset=dataset,
                rank=rank,
                kind=kind,
                n_runs=n_runs,
                gap_mean=gap_mean_agg,
                div_mean=div_mean_agg,
                pct=pct,
                pct_ratio_of_means_mean=float(np.mean(pct_per_run)),
                pct_ratio_of_means_min=float(np.min(pct_per_run)),
                pct_ratio_of_means_max=float(np.max(pct_per_run)),
                pct_mean_of_cmp_ratios_mean=float(np.mean(pct_cmp_means)),
                n_cmp_gap_gt_div=n_gt,
                n_cmp_div_nonpos=n_nonp,
                div_matches_rq1_table=div_matches,
            )
        )

    table_df = pd.DataFrame(table_rows)
    table_df.to_csv(
        os.path.join(out_dir, "mean_gap_table.csv"), index=False, float_format="%.8g"
    )
    print(f"Wrote mean_gap_table.csv ({len(table_df)} rows)")
    return all_ok


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--groups",
        nargs="+",
        default=["rq1_ag", "rq1_db"],
        choices=["rq1_ag", "rq1_db"],
    )
    parser.add_argument("--models", nargs="+", default=vc._MODELS)
    parser.add_argument("--ranks", nargs="+", type=int, default=[0, 64, 128])
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(5)))
    parser.add_argument("--out_dir", default=_DEFAULT_OUT_DIR)
    parser.add_argument(
        "--verify_only",
        action="store_true",
        help="Check eps and identity; write verify_report.csv; skip gap.",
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
        default=_EPS_TOL,
        help="Max relative eps deviation from the stored values (default 1e-5). "
        "Any other value needs --allow_cpu; only for the CPU smoke test.",
    )
    parser.add_argument(
        "--source_ag",
        default=_DEFAULT_SOURCE_AG,
        help="AG validation coupling subfolder (default: rq1_ag).",
    )
    parser.add_argument(
        "--source_db",
        default=_DEFAULT_SOURCE_DB,
        help="DB validation coupling subfolder (default: rq1_db).",
    )
    args = parser.parse_args()

    if args.eps_tol != _EPS_TOL and not args.allow_cpu:
        print(
            f"refusing --eps_tol={args.eps_tol!r}: only {_EPS_TOL!r} is accepted without "
            f"--allow_cpu (cpu arithmetic differs from the stored gpu eps; gpu runs must "
            f"reproduce it to {_EPS_TOL!r})"
        )
        sys.exit(2)

    os.makedirs(args.out_dir, exist_ok=True)

    if args.aggregate_only:
        ok = _aggregate(args.out_dir, args.groups, args.models, args.ranks, args.seeds)
        sys.exit(0 if ok else 1)

    n = 128  # all RQ1 runs used batch_size=128
    verify_rows = []
    any_failed = False

    for group in args.groups:
        K = 4 if "ag" in group else 14
        source_dir = os.path.join(
            "outputs",
            "rq1_geometry",
            "val_couplings",
            args.source_ag if "ag" in group else args.source_db,
        )

        for model in args.models:
            pooled, labels, train_npz_idx = _load_embeddings_numpy(group, model, K)

            for rank, _, seed, epsilon, train_dir in vc._rq1_runs(
                group, [model], args.ranks, args.seeds
            ):
                tag = f"{group} d_out{rank} {model} seed{seed}"
                print(f"\n--- {tag} ---")

                run_out_dir = os.path.join(
                    args.out_dir, "per_run", group, f"d_out{rank}"
                )
                os.makedirs(run_out_dir, exist_ok=True)
                npz_path = os.path.join(run_out_dir, f"{model}_seed{seed}.npz")

                if not args.verify_only and os.path.exists(npz_path):
                    print(f"  [skip] already exists: {npz_path}")
                    continue

                try:
                    res = _process_run(
                        pooled,
                        labels,
                        train_npz_idx,
                        source_dir,
                        train_dir,
                        group,
                        rank,
                        model,
                        seed,
                        epsilon,
                        K,
                        n,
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

                    gvr = res["gap_vs_cpu64_max_rel"]
                    gvr_str = (
                        f" gap_vs_cpu64={gvr:.2e}" if not np.isnan(float(gvr)) else ""
                    )
                    print(
                        f"  eps_max_rel={res['eps_max_rel']:.2e} "
                        f"bit_id={res['n_bit_identical']}/{res['n_total_entries']} "
                        f"disc_min_shift_median={res['disc_min_shift_median_rel']:.3g} "
                        f"disc_max_shift_frac={res['disc_max_shift_frac_pass']:.3g}"
                        + gvr_str
                    )

                    verify_rows.append(
                        dict(
                            group=group,
                            rank=rank,
                            model=model,
                            seed=seed,
                            passed=run_ok,
                            eps_check_passed=eps_ok,
                            eps_max_rel=float(res["eps_max_rel"]),
                            n_bit_identical=int(res["n_bit_identical"]),
                            n_total_entries=int(res["n_total_entries"]),
                            disc_min_shift_median_rel=float(
                                res["disc_min_shift_median_rel"]
                            )
                            if not np.isnan(float(res["disc_min_shift_median_rel"]))
                            else np.nan,
                            disc_max_shift_frac_pass=float(
                                res["disc_max_shift_frac_pass"]
                            )
                            if not np.isnan(float(res["disc_max_shift_frac_pass"]))
                            else np.nan,
                            gap_vs_cpu64_max_rel=float(gvr)
                            if not np.isnan(float(gvr))
                            else np.nan,
                        )
                    )

                    if not args.verify_only and run_ok:
                        save_dict = dict(
                            gap=res["gap"],
                            gap_cpu64=res["gap_cpu64"],
                            div=res["div"],
                            eps_new=res["eps_new"],
                            eps_stored=res["eps_stored"],
                            draw_idx=res["draw_idx"],
                            draw_idx_train_npz=res["draw_idx_train_npz"],
                            comparison_names=res["comparison_names"],
                            eps_max_rel=res["eps_max_rel"],
                            n_bit_identical=res["n_bit_identical"],
                            n_total_entries=res["n_total_entries"],
                            disc_min_shift_median_rel=res["disc_min_shift_median_rel"],
                            disc_max_shift_frac_pass=res["disc_max_shift_frac_pass"],
                            gap_vs_cpu64_max_rel=res["gap_vs_cpu64_max_rel"],
                            xla_flags=res["xla_flags"],
                            jax_version=res["jax_version"],
                            source_npz=res["source_npz"],
                        )
                        np.savez(npz_path, **save_dict)
                        print(f"  Saved to {npz_path}")

                except Exception as exc:
                    print(f"  [FAIL] {exc}")
                    traceback.print_exc()
                    any_failed = True
                    verify_rows.append(
                        dict(
                            group=group,
                            rank=rank,
                            model=model,
                            seed=seed,
                            passed=False,
                            eps_max_rel=np.nan,
                            n_bit_identical=0,
                            n_total_entries=0,
                            disc_min_shift_median_rel=np.nan,
                            disc_max_shift_frac_pass=np.nan,
                            gap_vs_cpu64_max_rel=np.nan,
                            error=str(exc),
                        )
                    )

                sys.stdout.flush()

            del pooled, labels, train_npz_idx

    if verify_rows:
        vdf = pd.DataFrame(verify_rows)
        vdf.to_csv(
            os.path.join(args.out_dir, "verify_report.csv"),
            index=False,
            float_format="%.8g",
        )
        print(f"\nWrote verify_report.csv ({len(vdf)} rows)")

    if args.verify_only:
        sys.exit(1 if any_failed else 0)

    if any_failed:
        print("Some runs failed; aggregation skipped.")
        sys.exit(1)

    ok = _aggregate(args.out_dir, args.groups, args.models, args.ranks, args.seeds)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
