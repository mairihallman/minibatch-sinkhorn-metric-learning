#!/usr/bin/env python
"""Fit LMNN on the full training split using blockwise.py and save L for evaluation.

The push term is tiled in (block_size × N) chunks on GPU with the exact hinge over all
impostors. Besides this tile, peak memory includes the projected embeddings, target and
pull-matrix arrays, optimizer state, autodiff and compilation intermediates, and
host-side PCA at reduced rank.

Outputs under baselines/lmnn/:
  lmnn_{dataset}_{model}_rank{rank}.npy           converged fit (or --allow_unconverged)
  lmnn_{dataset}_{model}_rank{rank}.meta.json     run settings and diagnostics

Without --allow_unconverged, an unconverged fit is written to .unconverged.npy and
.unconverged.meta.json instead. Any existing canonical file is left untouched.

Restarts (--restart_from) start from a saved reduced-rank transform and its .meta.json
settings, with a fresh float32 L-BFGS history. Explicit flags override saved settings.
Any float32 line-search failure on a restart can trigger the float64 retry.

Usage:
    python src/lmnn_gpu_precompute.py \\
        --dataset ag_news --embedding_model glove --rank 64
    python src/lmnn_gpu_precompute.py \\
        --restart_from baselines/lmnn/lmnn_dbpedia_14_fasttext_rank64.unconverged.npy
"""

import argparse
import hashlib
import inspect
import json
import os
import subprocess
import time
from datetime import datetime, timezone

import jax
import jaxlib
import jax.numpy as jnp
import numpy as np
import optax
import sklearn

from blockwise import lbfgs_minimize, lmnn_loss, target_neighbors, target_pull_matrix

# copied from eval_learned_metric.py, not imported, to keep this script standalone
MODEL_REGISTRY = {
    "word2vec": "word2vec",
    "glove": "glove",
    "fasttext": "fasttext",
    "mpnet": "all-mpnet-base-v2",
    "bge": "bge-large-en-v1.5",
}


def load_embeddings(dataset, embedding_model):
    """Full training split, no subsampling."""
    dir_name = MODEL_REGISTRY[embedding_model]
    path = f"embeddings/{dataset}/{dir_name}/train.npz"
    data = np.load(path)
    embeddings = data["pooled"].astype(np.float32)
    labels = data["labels"].astype(int)
    return embeddings, labels


def _validate_inputs(X, y, k, mu, block_size, rank):
    if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0:
        raise ValueError(f"X must be a nonempty 2D array, got shape {X.shape}.")
    if y.shape[0] != X.shape[0]:
        raise ValueError(f"y has {y.shape[0]} rows, X has {X.shape[0]} -- must match.")
    n_bad = int((~np.isfinite(X)).sum())
    if n_bad:
        raise ValueError(f"X has {n_bad} non-finite (NaN/Inf) entries.")
    if not np.all(np.isfinite(y)):
        raise ValueError("y has non-finite (NaN/Inf) labels.")
    if not np.array_equal(y, y.astype(np.int64)):
        raise ValueError("y must be integer-valued (found non-integer labels).")
    if k < 1:
        raise ValueError(f"--k must be >= 1, got {k}.")
    if not (0.0 <= mu <= 1.0):
        raise ValueError(f"--mu must be in [0, 1], got {mu}.")
    if block_size < 1:
        raise ValueError(f"--block_size must be >= 1, got {block_size}.")
    if rank < 0:
        raise ValueError(f"--rank must be >= 0 (0 = full rank), got {rank}.")


def _software_versions():
    return {"jax": jax.__version__, "jaxlib": jaxlib.__version__, "optax": optax.__version__,
            "numpy": np.__version__, "sklearn": sklearn.__version__}


def _git_info():
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True,
            cwd=os.path.dirname(os.path.abspath(__file__))).stdout.strip()
        return {"git_commit": commit}
    except Exception:
        return {"git_commit": None}


def main():
    run_start = time.perf_counter()
    restart_parser = argparse.ArgumentParser(add_help=False)
    restart_parser.add_argument("--restart_from", metavar="PATH.unconverged.npy",
        help="Start from the last accepted reduced-rank transform and its .meta.json settings.")
    restart, _ = restart_parser.parse_known_args()
    parser = argparse.ArgumentParser(description=__doc__, parents=[restart_parser],
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=restart.restart_from is None,
        help="Dataset subdir under embeddings/ (e.g. ag_news).")
    parser.add_argument("--embedding_model", required=restart.restart_from is None, choices=list(MODEL_REGISTRY),
        help=f"Which embedding model to fit LMNN on. One of: {list(MODEL_REGISTRY)}.")
    parser.add_argument("--rank", type=int, required=restart.restart_from is None,
        help="Output dimensionality (d_out) of the learned LMNN transform. "
             "Use 0 for full rank (d_out = d_in, no reduction).")
    parser.add_argument("--k", type=int, default=3,
        help="Number of target (same-class) neighbors per point (default 3, "
             "matches pylmnn/metric_learn).")
    parser.add_argument("--mu", type=float, default=0.5,
        help="Push-term weight in [0,1] (default 0.5 = equal coefficient "
             "weights, matches metric_learn's default regularization=0.5).")
    parser.add_argument("--block_size", type=int, default=1024,
        help="Number of query rows processed per tile; this tile dominates "
             "peak memory (roughly block_size * N) but is not the whole "
             "picture -- see the module docstring. Lower this if the GPU OOMs.")
    parser.add_argument("--max_iter", type=int, default=500,
        help="Upper bound on L-BFGS iterations (truncation only -- it does "
             "not affect the trajectory before that point; see "
             "blockwise.lbfgs_minimize's docstring).")
    parser.add_argument("--max_fun", type=int, default=15000,
        help="Approximate, post-iteration threshold on (inferred) function "
             "evaluations, independent of --max_iter -- not a strict bound; "
             "see blockwise.lbfgs_minimize's docstring.")
    parser.add_argument("--ftol", type=float, default=1e-6,
        help="Relative objective-reduction convergence tolerance, SciPy's "
             "exact test: (f_k - f_{k+1})/max(|f_k|,|f_{k+1}|,1) <= ftol. "
             "Default 1e-6 sits at blockwise._FTOL_FLOOR, set from a real "
             "float32-vs-float64 measurement on this loss, not a derived "
             "bound (see blockwise.py). "
             "See blockwise.lbfgs_minimize's docstring for the full stopping-"
             "rule design and how it does and doesn't match SciPy L-BFGS-B.")
    parser.add_argument("--gtol", type=float, default=1e-5,
        help="A custom, SCALED gradient convergence criterion motivated by "
             "this objective's scale (not SciPy's/pylmnn's absolute "
             "gradient tolerance, which is not usable here -- see "
             "blockwise.lbfgs_minimize's docstring): "
             "||grad||_inf / max(1, |f|) <= gtol. Convergence fires on "
             "EITHER this or --ftol, matching SciPy's OR semantics.")
    parser.add_argument("--allow_unconverged", action="store_true",
        help="Write an unconverged fit to the canonical output path "
             "(instead of a separate {path}.unconverged.npy) with "
             "converged=false recorded in its .meta.json sidecar. Without "
             "this flag, an unconverged fit never touches the canonical "
             "path -- see main()'s save logic.")
    parser.add_argument("--float64_fallback_max_iter", type=int, default=500,
        help="Maximum L-BFGS iterations for an automatic float64 retry when "
             "the float32 objective stalls above --gtol or its line search "
             "exhausts all configured trials (any line-search failure on "
             "restart). Default 500, use 0 to disable. "
             "The retry starts from the last accepted float32 iterate and "
             "recomputes the complete LMNN loss and gradient in float64.")
    if restart.restart_from is not None:
        input_path = restart.restart_from
        if not input_path.endswith(".npy"):
            parser.error("--restart_from must end in .npy")
        meta_path = input_path[:-4] + ".meta.json"
        if not os.path.isfile(input_path):
            parser.error(f"input does not exist: {input_path}")
        if not os.path.isfile(meta_path):
            parser.error(f"sidecar metadata does not exist: {meta_path}")
        with open(meta_path) as f:
            source = json.load(f)
        parser.set_defaults(**{name: str(source[name]) for name in (
            "dataset", "embedding_model", "rank", "k", "mu", "block_size",
            "max_iter", "max_fun", "ftol", "gtol")})
        parser.set_defaults(float64_fallback_max_iter=int(source.get("float64_fallback_max_iter", 500)))
    args = parser.parse_args()
    if args.restart_from is not None:
        warm_L = np.load(input_path)
        expected_shape = (int(source["d_out"]), int(source["d_in"]))
        if warm_L.shape != expected_shape:
            parser.error(f"warm start has shape {warm_L.shape}, expected {expected_shape}")
        if not np.isfinite(warm_L).all():
            parser.error("warm start contains NaN or Inf")
        if expected_shape[0] >= expected_shape[1]:
            parser.error("--restart_from expects a reduced-rank transform")
    if args.float64_fallback_max_iter < 0:
        raise SystemExit("--float64_fallback_max_iter must be >= 0.")

    print(f"Loading {args.dataset}/{args.embedding_model} train split (full, no subsampling)...")
    X, y = load_embeddings(args.dataset, args.embedding_model)
    _validate_inputs(X, y, args.k, args.mu, args.block_size, args.rank)
    # .data is a buffer view (not .tobytes()), so no extra copy of X/y just to hash --
    # matters at dbpedia_14 scale (X alone ~1.7GB)
    _hasher = hashlib.sha256()
    _hasher.update(np.ascontiguousarray(X).data)
    _hasher.update(np.ascontiguousarray(y).data)
    data_hash = _hasher.hexdigest()
    d_in = X.shape[1]
    d_out = d_in if args.rank == 0 else args.rank
    if args.restart_from is not None and (d_out, d_in) != expected_shape:
        parser.error(f"warm start has shape {expected_shape}, expected {(d_out, d_in)}")
    print(f"  {X.shape[0]} examples, d_in={d_in}, d_out={d_out}")

    t0 = time.time()
    print(f"Selecting {args.k} target neighbors per point (raw input space)...")
    targets = target_neighbors(X, y, k=args.k)
    print(f"  done ({time.time() - t0:.1f}s)")

    t0 = time.time()
    pull_matrix = target_pull_matrix(X, targets)
    print(f"Built target pull matrix ({time.time() - t0:.1f}s)")

    t0 = time.time()
    pca_info = {"pca_n_components": None, "pca_explained_variance_ratio": None}
    if args.restart_from is not None:
        L0 = jnp.asarray(warm_L.astype(np.float32, copy=False), dtype=jnp.float32)
        explained = source.get("pca_explained_variance_ratio")
        pca_info = {"pca_n_components": d_out,
                    "pca_explained_variance_ratio": float(explained) if explained is not None else 0.0}
    elif d_out == d_in:
        # identity at full rank, same as metric_learning.py's init_L and
        # metric_learn.LMNN init="auto" (identity when n_components == n_features)
        L0 = jnp.eye(d_out, d_in, dtype=jnp.float32)
    else:
        # PCA at reduced rank, same as metric_learn.LMNN init="auto" (PCA when
        # n_components < min(n_features, n_samples), always true here; its LDA
        # branch never fires bc rank 64 > n_classes-1 for both datasets).
        # truncated identity would keep just the first d_out raw coords and leave
        # the unit margin way oversized vs actual pairwise distances; PCA keeps
        # top-variance directions and gives L-BFGS a much better-conditioned start.
        # same deterministic solver as pca_projection
        from sklearn.decomposition import PCA
        pca = PCA(n_components=d_out, svd_solver="covariance_eigh")
        pca.fit(X)
        L0 = jnp.asarray(pca.components_, dtype=jnp.float32)
        pca_info = {"pca_n_components": d_out,
                    "pca_explained_variance_ratio": float(pca.explained_variance_ratio_.sum())}
    print(f"Initialized L0 ({time.time() - t0:.1f}s)")

    X_j, y_j = jnp.asarray(X), jnp.asarray(y)
    loss_fn = lambda L: lmnn_loss(
        L, X_j, y_j, targets, pull_matrix, mu=args.mu, block_size=args.block_size)
    result = lbfgs_minimize(
        loss_fn, L0, max_iter=args.max_iter, ftol=args.ftol, gtol=args.gtol,
        max_fun=args.max_fun)
    float32_result = result
    used_float64_fallback = False
    max_linesearch_steps = inspect.signature(lbfgs_minimize).parameters[
        "max_linesearch_steps"].default
    exhausted_float32_linesearch = (
        result.reason == "linesearch"
        and result.last_linesearch_steps >= max_linesearch_steps)
    restart_linesearch = (
        args.restart_from is not None and result.reason == "linesearch"
        and result.last_linesearch_steps < max_linesearch_steps)
    if ((result.f32_stall or exhausted_float32_linesearch or restart_linesearch)
            and args.float64_fallback_max_iter):
        used_float64_fallback = True
        trigger = ("objective resolution stall" if result.f32_stall
                   else f"line search failed after {result.last_linesearch_steps} trials" if restart_linesearch
                   else f"line search exhausted all {max_linesearch_steps} trials")
        print(f"Float32 {trigger} above gtol; retrying from the last accepted "
              "iterate with a complete float64 loss and gradient...")
        # x64 only now: enabling it at import can promote optax internals in the
        # nominal f32 solve, changing its trajectory and blowing up peak memory
        # even when no fallback runs
        jax.config.update("jax_enable_x64", True)
        # casting just the final scalar reduction wouldn't fix f32 search
        # directions, so every float operand is promoted: distances, hinge terms,
        # reductions, autodiff all in f64. labels/indices stay integer on purpose
        X64 = X_j.astype(jnp.float64)
        pull64 = pull_matrix.astype(jnp.float64)
        L64 = result.params.astype(jnp.float64)
        loss_fn64 = lambda L: lmnn_loss(
            L, X64, y_j, targets, pull64, mu=args.mu,
            block_size=args.block_size)
        fallback = lbfgs_minimize(
            loss_fn64, L64, max_iter=args.float64_fallback_max_iter,
            ftol=args.ftol, gtol=args.gtol, max_fun=args.max_fun)
        result = fallback._replace(
            reason=f"float64_{fallback.reason}",
            message=("float64 fallback after float32 stall: " + fallback.message),
            nit=float32_result.nit + fallback.nit,
            nfev=float32_result.nfev + fallback.nfev,
            f32_stall=fallback.f32_stall)
    L, final_loss = result.params, result.final_value

    print(f"Termination: reason={result.reason}  converged={result.converged}")
    print(f"  {result.message}")
    print(f"  nit={result.nit}  nfev={result.nfev}  final loss={final_loss:.4f}  "
          f"|g|inf={result.grad_inf:.4e}  |g|inf/max(1,|f|)={result.scaled_grad_inf:.4e}  "
          f"last_rel_reduction={result.last_rel_reduction:.4e}")

    L = np.asarray(L, dtype=np.float32)
    out_dir = "baselines/lmnn"
    os.makedirs(out_dir, exist_ok=True)
    base_name = f"lmnn_{args.dataset}_{args.embedding_model}_rank{args.rank}"
    canonical_path = os.path.join(out_dir, f"{base_name}.npy")

    # a failed/unconverged fit must never overwrite (or pass as) the canonical
    # artifact --eval_LMNN reads as a successful baseline. every outcome gets a
    # .meta.json; only converged (or --allow_unconverged) goes to the canonical
    # path, else *.unconverged.npy, so an existing good fit stays byte-for-byte
    # untouched
    if result.converged or args.allow_unconverged:
        out_path = canonical_path
    else:
        out_path = os.path.join(out_dir, f"{base_name}.unconverged.npy")
    meta_path = out_path[:-len(".npy")] + ".meta.json"

    if not result.converged:
        if used_float64_fallback:
            print("WARNING: the automatic float64 fallback did not converge "
                  f"(reason={result.reason}, scaled gradient="
                  f"{result.scaled_grad_inf:.4e}). Consider increasing "
                  "--float64_fallback_max_iter/--max_fun or inspecting the "
                  "line-search diagnostics; the float32 stall alone is not "
                  "accepted as convergence.")
        elif result.f32_stall:
            print("WARNING: L-BFGS was NOT reported as converged -- the objective "
                  "stopped changing at the float32 resolution floor "
                  f"(|g|inf/max(1,|f|)={result.scaled_grad_inf:.4e} is still above "
                  f"--gtol={args.gtol:.1e}), so stationarity is unverified -- a "
                  "genuinely ambiguous case, not a simple under-training one; a "
                  "looser --gtol or enabling the float64 fallback would be "
                  "needed to resolve it.")
        else:
            print(f"WARNING: L-BFGS did not converge (reason={result.reason}). "
                  "Rerun with a larger --max_iter/--max_fun or looser "
                  "--ftol/--gtol for a fully converged fit.")
        if out_path == canonical_path:
            print(f"  --allow_unconverged was passed: writing the unconverged fit "
                  f"to the canonical path anyway ({out_path}), converged=false "
                  "recorded in the .meta.json sidecar.")
        else:
            print(f"  Writing to {out_path} instead of the canonical path -- "
                  f"{canonical_path} is left untouched (any existing successful "
                  "fit there is not overwritten). Pass --allow_unconverged to "
                  "write an unconverged fit to the canonical path.")
    print(f"Fit complete. final loss = {final_loss:.4f}")

    try:
        peak = jax.devices()[0].memory_stats().get("peak_bytes_in_use")
        if peak is not None:
            print(f"Peak GPU memory: {peak / 1e9:.2f} GB")
    except Exception:
        pass

    # non-CLI lbfgs_minimize knobs, read off its signature so they can't drift
    # from blockwise.py's defaults
    _lbfgs_defaults = inspect.signature(lbfgs_minimize).parameters
    lbfgs_fixed_params = {
        name: _lbfgs_defaults[name].default
        for name in ("memory_size", "max_linesearch_steps", "slope_rtol", "curv_rtol")
    }

    meta = {
        "dataset": args.dataset, "embedding_model": args.embedding_model,
        "rank": args.rank, "d_in": d_in, "d_out": d_out, "k": args.k, "mu": args.mu,
        "block_size": args.block_size, "max_iter": args.max_iter,
        "max_fun": args.max_fun, "ftol": args.ftol, "gtol": args.gtol,
        "float64_fallback_max_iter": args.float64_fallback_max_iter,
        "used_float64_fallback": used_float64_fallback,
        "float32_termination": ({
            "reason": float32_result.reason,
            "message": float32_result.message,
            "nit": float32_result.nit,
            "nfev": float32_result.nfev,
            "final_value": float32_result.final_value,
            "grad_inf": float32_result.grad_inf,
            "scaled_grad_inf": float32_result.scaled_grad_inf,
            "last_linesearch_steps": float32_result.last_linesearch_steps,
        } if used_float64_fallback else None),
        **lbfgs_fixed_params, **pca_info,
        "converged": result.converged, "reason": result.reason,
        "message": result.message, "nit": result.nit, "nfev": result.nfev,
        "final_value": result.final_value, "grad_inf": result.grad_inf,
        "scaled_grad_inf": result.scaled_grad_inf,
        "last_rel_reduction": result.last_rel_reduction, "f32_stall": result.f32_stall,
        "last_linesearch_steps": result.last_linesearch_steps,
        "L_shape": list(L.shape),
        "data_hash": data_hash,
        "software_versions": _software_versions(),
        **_git_info(),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    if args.restart_from is not None:
        meta.update({
            "warm_start_path": os.path.relpath(input_path),
            "warm_start_source_converged": bool(source.get("converged", False)),
            "warm_start_source_nit": int(source.get("nit", 0)),
            "warm_start_source_final_value": source.get("final_value"),
            "fallback_gate_forced": restart_linesearch and used_float64_fallback,
            "actual_float32_failed_linesearch_steps": (
                float32_result.last_linesearch_steps if float32_result.reason == "linesearch" else None),
        })

    # array before metadata, both atomic (.tmp + os.replace): metadata never
    # describes a file that isn't fully on disk, and a kill mid-write can't leave
    # a truncated or mismatched pair. np.save appends .npy to a path without
    # one, so pass an open file or .tmp turns into .npy.tmp.npy
    npy_tmp = out_path + ".tmp"
    with open(npy_tmp, "wb") as f:
        np.save(f, L)
    os.replace(npy_tmp, out_path)
    meta_tmp = meta_path + ".tmp"
    with open(meta_tmp, "w") as f:
        json.dump(meta, f, indent=2)
    os.replace(meta_tmp, meta_path)
    print(f"Saved LMNN L {L.shape} -> {out_path}  (metadata -> {meta_path})")
    elapsed = time.perf_counter() - run_start
    hours, remainder = divmod(elapsed, 3600)
    minutes, seconds = divmod(remainder, 60)
    print(f"Total wall-clock time: {int(hours):02d}:{int(minutes):02d}:{seconds:05.2f}")


if __name__ == "__main__":
    main()
