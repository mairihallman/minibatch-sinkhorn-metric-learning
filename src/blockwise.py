"""Blockwise LMNN objective and L-BFGS optimizer on GPU.

A dense N×N float32 distance matrix does not fit in GPU memory on full training splits
(120k rows on AG News is 57.6 GB; 560k rows on DBpedia is 1.25 TB). The push term splits
over query rows, so we process queries in blocks of block_size against all N keys,
giving an O(block_size * N) distance tile. See lmnn_gpu_precompute.py for other peak
memory contributors.

jax.lax.scan compiles the block body once, and jax.checkpoint recomputes per-block
intermediates during autodiff instead of storing all blocks.

L has shape (d_out, d_in), matching metric_learning.py. Projecting Z = X @ L.T gives
d(u, v)² = ‖L(u − v)‖² as squared Euclidean distance in Z.

Optimizing L directly is non-convex, unlike the LMNN SDP in M = L.T @ L. Solutions can
depend on initialization and stop at a local or factorization-induced stationary point.
See lmnn_gpu_precompute.py for initialization and restarts.
"""
import os
import time
from typing import NamedTuple, Optional

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
import jax.numpy as jnp
import numpy as np
import optax
import optax.tree_utils as otu

# share .jax_cache with metric_learning.py
jax.config.update("jax_compilation_cache_dir",
                   os.environ.get("JAX_COMPILATION_CACHE_DIR", ".jax_cache"))
def _sqdist(A, B):
    """Squared Euclidean distances between A (m, d) and B (n, d), shape (m, n). Uses
    ‖a‖² + ‖b‖² - 2 a·b and clamps at 0 to avoid negative values from cancellation."""
    a2 = jnp.sum(A * A, axis=1, keepdims=True)
    b2 = jnp.sum(B * B, axis=1)[None, :]
    return jnp.maximum(a2 + b2 - 2.0 * (A @ B.T), 0.0)


def _iter_blocks(n, block_size):
    for start in range(0, n, block_size):
        yield start, min(start + block_size, n)


def _topk_neighbors_block(Xr, Xall, row_offset, k):
    """Return (b, k) column indices of the k nearest rows in Xall (nc, d) for each row
    of Xr (b, d), excluding self.

    row_offset is the starting row of Xr within Xall; k must be static for
    jax.lax.top_k. Ties at the k-th distance are broken by ascending column index, so
    the set of k indices does not depend on how the backend orders ties. Their order
    within each row is unspecified."""
    D = _sqdist(Xr, Xall)                                          # (b, nc)
    nc = Xall.shape[0]
    b = Xr.shape[0]
    local_rows = row_offset + jnp.arange(b)
    self_mask = local_rows[:, None] == jnp.arange(nc)[None, :]
    D = jnp.where(self_mask, jnp.inf, D)

    neg_vals, idx = jax.lax.top_k(-D, k)                           # (b, k), ascending D
    tau = -neg_vals[:, -1:]                                        # boundary distance, (b, 1)
    m = jnp.sum(D < tau, axis=1)                                   # (b,) strictly-closer count

    col = jnp.arange(nc)[None, :]
    tie_key = jnp.where(D == tau, col, nc)                         # nc = sentinel, sorts last
    boundary_idx = -jax.lax.top_k(-tie_key, k)[0]                  # (b, k) ascending tied column idx

    j = jnp.arange(k)[None, :]
    is_boundary = j >= m[:, None]
    rel = jnp.clip(j - m[:, None], 0, None)
    candidate = jnp.take_along_axis(boundary_idx, rel, axis=1)
    return jnp.where(is_boundary, candidate, idx)


def target_neighbors(X, y, k=3, block_size=2048):
    """Find the k nearest same-class neighbors of each row of X (N, d_in) in float32
    input space.

    Returns an (N, k) array of global row indices. Ties are broken by ascending row
    index. Raises ValueError if any class has k or fewer points."""
    X_np = np.asarray(X, dtype=np.float32)
    y_np = np.asarray(y)
    N = X_np.shape[0]
    targets = np.empty((N, k), dtype=np.int64)
    topk_jit = jax.jit(_topk_neighbors_block, static_argnums=(3,))
    for label in np.unique(y_np):
        idx = np.nonzero(y_np == label)[0]
        nc = idx.shape[0]
        if nc <= k:
            raise ValueError(f"class {label} has {nc} points, need > k={k}")
        Xc = jnp.asarray(X_np[idx])
        for start, end in _iter_blocks(nc, block_size):
            order = np.asarray(topk_jit(Xc[start:end], Xc, start, k))   # (b, k) local idx
            targets[idx[start:end]] = idx[order]
    return jnp.asarray(targets)


def target_pull_matrix(X, targets, block_size=4096):
    """Compute the pull matrix G = sum_{i, j in targets[i]} (x_i - x_j)(x_i - x_j)^T.

    X has shape (N, d_in) and targets has shape (N, k). Returns shape (d_in, d_in) in
    X's dtype; the LMNN pull term is (1 - mu) * tr(L @ G @ L.T)."""
    X = jnp.asarray(X)
    N, d_in = X.shape
    total = jnp.zeros((d_in, d_in), dtype=X.dtype)
    for start, end in _iter_blocks(N, block_size):
        X_r = X[start:end]                          # (B, d_in)
        X_t = X[targets[start:end]]                  # (B, k, d_in)
        diff = (X_r[:, None, :] - X_t).reshape(-1, d_in)
        total = total + diff.T @ diff
    return total


def _lmnn_scan_body(Z, y):
    """Return a jax.checkpoint-wrapped scan body for one query block of the push loss.

    Closes over keys Z (N, d_out) and labels y (N,). Each block is (Z_r, y_r, Z_t,
    valid_r) of shapes (B, d_out), (B,), (B, k, d_out), and (B,). Loops over k one at a
    time to avoid a (B, k, N) hinge tensor. carry holds the unweighted push sum; valid_r
    masks padded rows."""
    N = Z.shape[0]

    def body(carry, block):
        Z_r, y_r, Z_t, valid_r = block                      # Z_t: (B, k, d_out)
        D_il = _sqdist(Z_r, Z)                               # (B, N)
        diff_class = y_r[:, None] != y[None, :]              # (B, N)
        k = Z_t.shape[1]
        contrib = jnp.zeros((), dtype=Z.dtype)
        for j in range(k):
            # D_ij as a direct difference (exact, no cancellation) is affordable
            # bc there are only k targets. D_il uses _sqdist's expansion bc a
            # direct (B, N, d) difference against all N keys would be
            # O(block_size*N*d) memory, which defeats the whole blockwise point.
            # different formulas on purpose; _sqdist's clamp keeps both >= 0
            Dij_j = jnp.sum((Z_r - Z_t[:, j, :]) ** 2, axis=-1)      # (B,)
            hinge_j = jax.nn.relu((1.0 + Dij_j)[:, None] - D_il)     # (B, N)
            hinge_j = jnp.where(diff_class, hinge_j, 0.0)
            hinge_j = jnp.where(valid_r[:, None], hinge_j, 0.0)
            contrib = contrib + jnp.sum(hinge_j)
        return carry + contrib, None

    return jax.checkpoint(body)


def lmnn_loss(L, X, y, targets, pull_matrix, mu=0.5, block_size=1024):
    """Blockwise LMNN objective:

        loss = (1 - mu) * sum_{i, j in targets[i]} D_ij
             + mu * sum_{i, j in targets[i]} sum_{l: y_l != y_i}
                        max(0, 1 + D_ij - D_il)

    where D_ij = ‖L(x_i − x_j)‖². Expects L (d_out, d_in), X (N, d_in), y (N,), and
    targets (N, k), plus pull_matrix (d_in, d_in) from target_pull_matrix(X, targets).
    The query axis is padded to a multiple of block_size and the padded rows are masked
    out; all N keys are used in each block."""
    X = jnp.asarray(X)
    y = jnp.asarray(y)
    N = X.shape[0]
    pull = (1.0 - mu) * jnp.trace(L @ pull_matrix @ L.T)

    Z = X @ L.T                                       # (N, d_out), computed once

    n_blocks = -(-N // block_size)
    pad = n_blocks * block_size - N

    Z_q = jnp.pad(Z, ((0, pad), (0, 0)))
    y_q = jnp.pad(y, (0, pad), constant_values=-1)
    targets_q = jnp.pad(targets, ((0, pad), (0, 0)), constant_values=0)
    valid_q = jnp.pad(jnp.ones((N,), dtype=bool), (0, pad), constant_values=False)
    Z_t_q = Z[targets_q]                               # (N_pad, k, d_out)

    k = targets.shape[1]
    blocks = (
        Z_q.reshape(n_blocks, block_size, -1),
        y_q.reshape(n_blocks, block_size),
        Z_t_q.reshape(n_blocks, block_size, k, -1),
        valid_q.reshape(n_blocks, block_size),
    )
    push, _ = jax.lax.scan(
        _lmnn_scan_body(Z, y), jnp.zeros((), dtype=Z.dtype), blocks)
    return pull + mu * push


# the lmnn loss is a plain f32 sum of matmuls and big (N-sized) reductions.
# f32 eps is the spacing of one value, not a bound on accumulated error for
# that, and isn't device-independent either
_F32_EPS = float(np.finfo(np.float32).eps)          # 1.1920929e-07

# _FTOL_FLOOR is measured, not derived from _F32_EPS. accepted f32 L-BFGS
# lmnn_loss iterates (near convergence, where rel reductions are small -- not
# random points) were re-evaluated in f64 on synthetic LMNN problems,
# N in {600, 3000, 12000}, d_in=20, d_out=10, k=3, mu=0.5, block_size=1024, CPU.
# rel error of a single f32 loss eval vs f64: median 1.6e-7, p95 4.3e-7,
# max 5.0e-7, roughly flat in N. rel_red down to ~8e-8 was still real signal
# (same sign as f64, within ~10%), so the floor isn't set at the per-eval error
# scale (would reject real small reductions) but at ~2x its max: rel_red is a
# difference of two noisy evals, so its worst-case spurious size is bounded by
# the sum of their errors, ~1e-6. not validated at production scale (ag_news
# N=120k, dbpedia_14 N=560k are way above tested N) -- measured range, not a
# proven bound.
_FTOL_FLOOR = 1e-6
_INCREASE_NOISE_TOL = 1e-6


def _classify_step(rel_red, sg_inf, decrease_error, ftol, gtol,
                   resolution_eps=_F32_EPS):
    """Classify one finite candidate iterate (or the initial point with rel_red=None).

    Returns None to keep iterating, or (reason, message, converged, f32_stall). Checks
    line-search failure (beyond _INCREASE_NOISE_TOL), then gtol, then ftol against
    resolution_eps. See lbfgs_minimize for the stopping rules."""
    if decrease_error > _INCREASE_NOISE_TOL:
        return "linesearch", (
            "line search failed to find sufficient decrease beyond the "
            f"float32 noise tolerance (relative decrease_error={decrease_error:.3e}, "
            f"tolerance={_INCREASE_NOISE_TOL:.3e})"
        ), False, False
    if rel_red is not None and rel_red < -_INCREASE_NOISE_TOL:
        return "linesearch", (
            f"objective increased (rel_red={rel_red:+.3e}); optax's zoom "
            "line search, unlike SciPy's More-Thuente search, does not "
            "guarantee monotone decrease on a curvature failure"
        ), False, False
    if sg_inf <= gtol:
        at_x0 = " at x0" if rel_red is None else ""
        return "gtol", (
            f"CONVERGENCE: scaled gradient inf-norm {sg_inf:.3e} <= gtol={gtol:.3e}{at_x0}"
        ), True, False
    if rel_red is not None and 0.0 <= rel_red <= ftol:
        if rel_red > resolution_eps:
            return "ftol", (
                f"CONVERGENCE: relative reduction {rel_red:.3e} <= ftol={ftol:.3e}"
            ), True, False
        return "ftol_stall_f32", (
            f"relative reduction {rel_red:.3e} is at or below the working "
            f"dtype's floating-point "
            f"resolution floor ({resolution_eps:.3e}) -- NOT reported as "
            f"convergence (scaled gradient {sg_inf:.3e} is still above "
            f"gtol={gtol:.3e})"
        ), False, True
    return None


class LbfgsResult(NamedTuple):
    """Result of lbfgs_minimize.

    params, final_value, grad_inf, scaled_grad_inf, last_rel_reduction, and nit describe
    the last accepted iterate, or params0 if its value or gradient is non-finite.
    Rejected candidates are discarded. nfev includes rejected and non-finite attempts,
    and last_linesearch_steps is from the last attempted step. See lbfgs_minimize for
    the values of reason."""
    params: jnp.ndarray
    final_value: float
    converged: bool
    reason: str            # "ftol" | "gtol" | "maxiter" | "maxfun" |
                            # "linesearch" | "ftol_stall_f32" | "nonfinite"
    message: str
    nit: int
    nfev: int
    grad_inf: float
    scaled_grad_inf: float
    last_rel_reduction: float
    f32_stall: bool
    last_linesearch_steps: int


def lbfgs_minimize(loss_fn, params0, *, max_iter=500, ftol=1e-6, gtol=1e-5,
                    max_fun=15000, memory_size=10, max_linesearch_steps=20,
                    slope_rtol=1e-3, curv_rtol=0.9, verbose=True,
                    iterate_callback=None):
    """Minimize loss_fn(params) on-device with optax.lbfgs in params0's dtype (float32
    or float64). Raises ValueError in float32 if ftol < _FTOL_FLOOR (1e-6, measured from
    float32 loss noise); smaller values are allowed in float64.

    At params0, a non-finite value or gradient stops with "nonfinite" and returns
    params0; the gradient test stops with "gtol" (converged=True). Per step, define
    scale = max(|f_k|, |f_{k+1}|, 1) and rel_red = (f_k - f_{k+1}) / scale; then check:

      1. Non-finite value or gradient: discard candidate and stop with "nonfinite".
      2. Line-search failure (decrease_error / scale > 1e-6 or rel_red < -1e-6, using
         _INCREASE_NOISE_TOL = 1e-6 in both dtypes): discard candidate and stop with
         "linesearch".
      3. Scaled gradient test (‖grad‖_inf / max(1, |f|) <= gtol): keep candidate and
         stop with "gtol" (converged=True). The test is scaled for the objective's
         magnitude and is not invariant to additive shifts or reparameterizations.
      4. Relative reduction (0 <= rel_red <= ftol): keep candidate; stop with "ftol"
         (converged=True) if rel_red > eps (the working dtype's machine epsilon), or
         "ftol_stall_f32" (f32_stall=True, converged=False).
      5. Evaluation limit (nfev >= max_fun): keep candidate and stop with "maxfun".
      6. Iteration limit (max_iter steps finished): keep last accepted iterate and stop
         with "maxiter".

    max_iter only truncates the loop and does not change earlier iterates. max_fun is
    approximate and checked after an iteration: nfev is inferred from ZoomLinesearchInfo
    as 1 + sum(num_linesearch_steps + 1), so a run can exceed max_fun.

    Like SciPy L-BFGS-B, this uses the same ftol formula, checks gtol at params0 and
    before ftol, converges when either test passes, and keeps max_iter and max_fun
    independent. Unlike SciPy, the gradient test is scaled, there are no bounds, and
    optax's zoom line search gives different trajectories and does not guarantee
    decrease on curvature failure. It also runs in params0's dtype instead of always
    float64, infers nfev, and adds the "linesearch" and "ftol_stall_f32" reasons.

    iterate_callback, if given, is called as iterate_callback(nit, params, value, grad)
    at nit=0 and after each accepted step (never for rejected or non-finite steps)."""
    params_dtype = jnp.asarray(params0).dtype
    is_float32 = params_dtype == jnp.dtype(jnp.float32)
    if is_float32 and ftol < _FTOL_FLOOR:
        raise ValueError(
            f"ftol={ftol:.3e} is below _FTOL_FLOOR={_FTOL_FLOOR:.1e}, set from "
            "a real float32-vs-float64 measurement on this loss (see "
            "_FTOL_FLOOR's comment above): "
            "a relative reduction below roughly this scale can be entirely "
            "explained by float32 evaluation noise, so ftol can't reliably "
            "be set tighter than this without switching to float64.")

    solver = optax.lbfgs(
        memory_size=memory_size,
        linesearch=optax.scale_by_zoom_linesearch(
            max_linesearch_steps=max_linesearch_steps,
            initial_guess_strategy="one",
            slope_rtol=slope_rtol, curv_rtol=curv_rtol))
    params = params0
    opt_state = solver.init(params)
    value_and_grad = optax.value_and_grad_from_state(loss_fn)
    resolution_eps = float(np.finfo(np.dtype(params_dtype)).eps)

    def scaled_grad_inf(value, grad):
        g_inf = float(jnp.max(jnp.abs(grad)))
        return g_inf, g_inf / max(1.0, abs(float(value)))

    t_start = time.time()
    value, grad = value_and_grad(params, state=opt_state)
    nfev = 1
    grad_inf, sg_inf = scaled_grad_inf(value, grad)
    if verbose:
        print(f"  iter    0  loss={float(value):.6f}  |g|inf={grad_inf:.3e}  "
              f"|g|inf/max(1,|f|)={sg_inf:.3e}  "
              f"(compile + initial eval: {time.time() - t_start:.1f}s)")
    if iterate_callback is not None:
        iterate_callback(0, params, value, grad)

    reason = "maxiter"
    message = "iteration limit reached before any stopping criterion fired"
    converged = False
    nit = 0
    last_rel_reduction = float("nan")
    f32_stall = False
    last_linesearch_steps = 0

    if not (bool(jnp.isfinite(value)) and bool(jnp.all(jnp.isfinite(grad)))):
        reason, message = "nonfinite", (
            "non-finite value/gradient at params0 -- returning params0 unchanged")
        converged = False
    # scipy checks pgtol at x0 before any line search
    elif (decision := _classify_step(
            None, sg_inf, 0.0, ftol, gtol, resolution_eps)) is not None:
        reason, message, converged, f32_stall = decision
    else:
        for i in range(max_iter):
            t_iter = time.time()
            updates, opt_state = solver.update(
                grad, opt_state, params, value=value, grad=grad, value_fn=loss_fn)
            new_params = optax.apply_updates(params, updates)
            new_value, new_grad = value_and_grad(new_params, state=opt_state)
            info = otu.tree_get(opt_state, "ZoomLinesearchInfo")
            ls_steps = int(info.num_linesearch_steps)
            last_linesearch_steps = ls_steps
            decrease_error = float(info.decrease_error)
            nfev += ls_steps + 1

            finite = bool(jnp.isfinite(new_value)) and bool(jnp.all(jnp.isfinite(new_grad)))
            if not finite:
                reason, message = "nonfinite", (
                    f"non-finite value/gradient at iterate {i + 1} -- returning last finite params")
                converged = False
                break

            # classify the candidate before committing anything -- a line-search
            # failure must never reach params/value/grad, the callback, or the
            # caller (see _classify_step's first two branches)
            prev_value = float(value)
            cand_loss = float(new_value)
            cand_grad_inf, cand_sg_inf = scaled_grad_inf(new_value, new_grad)
            loss_scale = max(abs(prev_value), abs(cand_loss), 1.0)
            cand_rel_red = (prev_value - cand_loss) / loss_scale
            decrease_error_rel = decrease_error / loss_scale
            decision = _classify_step(
                cand_rel_red, cand_sg_inf, decrease_error_rel, ftol, gtol,
                resolution_eps)

            if decision is not None and decision[0] == "linesearch":
                reason, message, converged, f32_stall = decision
                if verbose:
                    print(f"  iter {i + 1:4d}  REJECTED (linesearch)  "
                          f"cand_loss={cand_loss:.6f}  rel_red={cand_rel_red:+.6e}  "
                          f"ls_steps={ls_steps}  ({time.time() - t_iter:.1f}s)")
                break  # params/opt_state untouched

            # accept
            nit = i + 1
            value, grad = new_value, new_grad
            loss = cand_loss
            grad_inf, sg_inf = cand_grad_inf, cand_sg_inf
            rel_red = cand_rel_red
            last_rel_reduction = rel_red
            params = new_params

            if verbose:
                print(f"  iter {nit:4d}  loss={loss:.6f}  rel_red={rel_red:+.6e}  "
                      f"|g|inf/max(1,|f|)={sg_inf:.3e}  ls_steps={ls_steps}  "
                      f"({time.time() - t_iter:.1f}s)")
            if iterate_callback is not None:
                iterate_callback(nit, params, value, grad)

            if decision is not None:
                reason, message, converged, f32_stall = decision
                break
            if nfev >= max_fun:
                reason, message = "maxfun", f"function evaluation limit ({max_fun}) reached"
                converged = False
                break
        else:
            reason, message = "maxiter", f"iteration limit ({max_iter}) reached"
            converged = False

    final_value = float(value)
    return LbfgsResult(
        params=params, final_value=final_value, converged=converged, reason=reason,
        message=message, nit=nit, nfev=nfev, grad_inf=grad_inf,
        scaled_grad_inf=sg_inf, last_rel_reduction=last_rel_reduction,
        f32_stall=f32_stall, last_linesearch_steps=last_linesearch_steps)
