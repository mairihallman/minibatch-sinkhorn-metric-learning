"""Checkpoint selection by an exponentially weighted moving average (EWMA) of a
per-update validation loss, installed as a runtime patch on metric_learning.py. Use with
--val_by loss (required) and --val_repeats 1.

After each applied update, two fresh disjoint batches of size batch_size per class are
drawn from the validation split for the same class pair (a, b) used in the update. The
raw validation loss is validation_loss_contrastive evaluated on those batches at the
post-update L. A sample enters the EWMA only if the loss and regularization term are
finite, the averaged between-class divergence and both within-class divergences are
finite and strictly positive, and at least 60% (2 * _SINKHORN_MIN_CONVERGED_FRAC) of the
12 Sinkhorn solves converged. Invalid samples leave the EWMA unchanged.

The checkpoint interval is patched to log_every = max(1, 12800 // batch_size). The EWMA
starts at the first valid sample and updates as m_t = alpha * l_t + (1 - alpha) *
m_{t-1} with alpha = 2 / (log_every + 1). Update 0 gets score +inf without evaluating
validation loss. At every log_every applied updates, run_experiment sees the current
EWMA as the validation loss, or an invalid check if no valid sample has occurred yet. At
the end of training it restores the checkpoint with the lowest EWMA, or L_init if no
checkpoint had a finite EWMA.

On completed runs with save_run_data=True, six fields are added to run_data:
  - val_iter_loss: raw validation loss per applied update (NaN if invalid)
  - val_iter_ewma: EWMA per applied update (NaN before the first valid sample)
  - val_iter_class_a, val_iter_class_b: class pair (a, b) per applied update
  - ewma_alpha, log_every: scalar smoothing constant and checkpoint interval

Aborted seeds: in addition to run_experiment's own aborts, a run aborts before its next
attempt if the last _SINKHORN_FAIL_LIMIT (100) attempts were all skipped, including
skips in the [30%, 60%) convergence band. SinkhornNotSinkhorning is caught once update 0
has recorded L_init, so other seeds still run. When save_L_path is set, the best-EWMA L
so far (or L_init) is saved as {model}_seed{seed}_failed.npy, with a matching
_failed.npz file holding reason, n_applied, best_ewma, and the four val_iter_* arrays.
The _failed.npy name still matches eval_learned_metric.py's {model}_seed*.npy glob, so
aborted seeds are still evaluated. Their precision is also returned to
run_experiment_multi_seed.

Diagnostics: pass install_diag and diag_dir to patch() to install ot_diagnostics.py
between the wrappers. Checkpoint diagnostics then see only the fixed training-batch
calls (not the per-step or selection validation calls), so they stay 1:1 with
eval_updates. Because ot_diagnostics.py wraps outside the abort handler, an aborted seed
still writes its partial diagnostics. When diag_dir is given, the file is renamed to
{model}_seed{seed}_failed.npz in diag_dir.
"""

import inspect
import os
import re
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

_STEPS_X_BATCH = 100 * 128     # log_every * batch_size
_LOG_EVERY_OLD = "log_every = min(max(1, n_updates // 10), 100)"
_LOG_EVERY_NEW = f"log_every = max(1, {_STEPS_X_BATCH} // batch_size)"


def log_every_for(batch_size):
    return max(1, _STEPS_X_BATCH // batch_size)


def ewma_alpha_for(batch_size):
    return 2.0 / (log_every_for(batch_size) + 1)


def _patch_log_every(module):
    # log_every is a local in run_experiment, so redefine the function from its own
    # source with that one line swapped
    lines, start = inspect.getsourcelines(module.run_experiment)
    src = "".join(lines)
    if src.count(_LOG_EVERY_OLD) != 1:
        raise RuntimeError(
            f"expected exactly one `{_LOG_EVERY_OLD}` in run_experiment, found "
            f"{src.count(_LOG_EVERY_OLD)}; metric_learning.py changed, update the patch")
    src = src.replace(_LOG_EVERY_OLD, _LOG_EVERY_NEW)
    # pad so tracebacks still point at the real line numbers
    exec(compile("\n" * (start - 1) + src, module.__file__, "exec"), module.__dict__)


def patch(module, install_diag=None, diag_dir=None):
    """Patch module (metric_learning) for EWMA checkpoint selection. install_diag is an
    optional callable(module) that installs ot_diagnostics.py between the wrappers. If
    diag_dir is also given, an aborted seed's file there is renamed to *_failed.npz."""
    _patch_log_every(module)    # first: orig_run below must be the redefined one

    min_conv = 2 * module._SINKHORN_MIN_CONVERGED_FRAC
    orig_pair = module.sample_class_pair_with_within
    orig_bank = module.sample_validation_bank
    orig_train_grads = module.train_grads
    orig_apply = module.apply_grads_checked
    orig_val_loss = module.validation_loss_contrastive    # raw, for the per-step val losses
    pass_val = {"fn": orig_val_loss}    # what the diagnostic-bank calls go through
    orig_run = module.run_experiment

    st = SimpleNamespace()

    def reset():
        st.bank = None        # the object run_experiment hands to the selection call
        st.pools = None       # per-class validation pools
        st.pair = None
        st.vkey = None
        st.hp = None
        st.ewma = None
        st.n_applied = 0
        st.n_valid = 0
        st.n_unapplied = 0    # consecutive attempts that didn't apply
        st.best_ewma = float("inf")
        st.best_L = None      # what run_experiment would restore right now
        st.val_emb = st.val_lab = None
        st.failed = False
        st.log = {k: [] for k in ("loss", "ewma", "a", "b")}

    reset()

    def sample_pair(pooled, labels, batch_size, rng_key, n_classes,
                    pair_weights=None, pools=None):
        assert pair_weights is None, "ewma_selection assumes the uniform pair draw"
        # same draw the original makes, just to know which classes this step used
        pair_id = int(jax.random.randint(jax.random.split(rng_key, 3)[0], (), 0,
                                         n_classes * (n_classes - 1)))
        a = pair_id // (n_classes - 1)
        b = pair_id % (n_classes - 1)
        if b >= a:
            b += 1
        st.pair = (a, b)
        st.vkey = jax.random.fold_in(rng_key, 1)
        return orig_pair(pooled, labels, batch_size, rng_key, n_classes, pair_weights, pools)

    def sample_bank(pooled, labels, batch_size, rng_key, n_classes, n_repeats):
        # only called when val_by=loss; the bank itself is just a sentinel, the
        # per-step banks are drawn from these pools
        st.pools = [jnp.asarray(pooled[labels == c]) for c in range(n_classes)]
        st.val_emb, st.val_lab = pooled, labels
        st.bank = orig_bank(pooled, labels, batch_size, rng_key, n_classes, n_repeats)
        return st.bank

    def train_grads_w(L, L_init, x_a, x_a_prime, x_b, x_b_prime, reg_lambda,
                      epsilon=0.05, max_iter=300, threshold=module._SINKHORN_THRESHOLD,
                      within_floor=1e-6):
        if st.n_unapplied >= module._SINKHORN_FAIL_LIMIT:
            raise module.SinkhornNotSinkhorning(
                f"{st.n_unapplied} consecutive attempts without an applied update "
                f"({st.n_applied} applied so far); aborting this run.")
        st.n_unapplied += 1     # reset in apply_w when this attempt turns out to apply
        st.hp = dict(L_init=L_init, reg_lambda=reg_lambda, epsilon=epsilon, max_iter=max_iter,
                     threshold=threshold, within_floor=within_floor, batch=x_a.shape[0])
        return orig_train_grads(L, L_init, x_a, x_a_prime, x_b, x_b_prime, reg_lambda,
                                epsilon, max_iter, threshold, within_floor=within_floor)

    def apply_w(L, opt_state, optimizer, grads):
        out = orig_apply(L, opt_state, optimizer, grads)
        if not bool(out[0]):
            return out    # skipped step, L unchanged, nothing to validate
        st.n_applied += 1
        st.n_unapplied = 0

        hp, (a, b) = st.hp, st.pair
        bs = hp["batch"]
        pa, pb = st.pools[a], st.pools[b]
        if pa.shape[0] < 2 * bs or pb.shape[0] < 2 * bs:
            raise ValueError(
                f"validation split too small for two disjoint val batches of {bs}: "
                f"{pa.shape[0]} / {pb.shape[0]} examples in classes {a} / {b}")
        ka, kb = jax.random.split(st.vkey)
        ia = jax.random.choice(ka, pa.shape[0], (2 * bs,), replace=False)
        ib = jax.random.choice(kb, pb.shape[0], (2 * bs,), replace=False)
        bank = jnp.stack([jnp.stack([pa[ia[:bs]], pa[ia[bs:]]]),
                          jnp.stack([pb[ib[:bs]], pb[ib[bs:]]])])[None]   # (1, 2, 2, bs, d)

        loss, _, _, _, _, conv, _, valid = orig_val_loss(
            out[1], hp["L_init"], bank, hp["reg_lambda"], hp["epsilon"], hp["max_iter"],
            hp["threshold"], within_floor=hp["within_floor"])
        loss = float(loss)
        good = bool(valid) and float(conv) >= min_conv
        if good:
            alpha = ewma_alpha_for(bs)
            st.ewma = loss if st.ewma is None else alpha * loss + (1 - alpha) * st.ewma
            st.n_valid += 1

        st.log["loss"].append(loss if good else float("nan"))
        st.log["ewma"].append(float("nan") if st.ewma is None else st.ewma)
        st.log["a"].append(a)
        st.log["b"].append(b)
        return out

    def val_loss_w(L, L_init, class_batches, reg_lambda, epsilon=0.05, max_iter=300,
                   threshold=module._SINKHORN_THRESHOLD, within_floor=1e-6):
        if st.bank is None or class_batches is not st.bank:
            # training-split diagnostic, untouched (logged by ot_diagnostics if installed)
            return pass_val["fn"](L, L_init, class_batches, reg_lambda, epsilon, max_iter,
                                  threshold, within_floor=within_floor)
        if st.n_applied == 0:
            m, ok = float("inf"), True     # update 0: any real checkpoint beats it
            st.best_ewma, st.best_L = m, L
        elif st.ewma is None:
            m, ok = float("nan"), False
        else:
            m, ok = st.ewma, True
            if m < st.best_ewma:           # same strict improvement test run_experiment uses
                st.best_ewma, st.best_L = m, L
        z = jnp.float32(0.0)
        # (loss, between, within, reg, iters, conv_frac, all_converged, all_valid)
        return m, z, z, z, z, 1.0, ok, ok

    def failed_seed(name, kwargs, err):
        """Save the best-EWMA L so far (_failed.npy) and its failure metadata and logs
        (_failed.npz) when save_L_path is set. Return its precision on the same final
        evaluation pool and by the same formula as run_experiment's [After] line."""
        L = st.best_L
        st.failed = True
        if kwargs.get("test_pooled") is not None and kwargs.get("test_labels") is not None:
            emb, lab = kwargs["test_pooled"], kwargs["test_labels"]
        else:
            emb, lab = st.val_emb, st.val_lab    # run_experiment's own fallback
        ks = module.resolve_precision_ks(
            kwargs.get("precision_at_k", 10), lab, kwargs.get("n_classes", 2), same_set=True)
        curve = module.retrieval_per_query(emb, lab, emb, lab, L, max(ks), "precision")
        after = {kv: float(curve[:, kv - 1].mean()) for kv in ks}

        print(f"\n  [FAILED] {name}: {err}")
        print(f"  [FAILED] using the best-EWMA L so far (ewma={st.best_ewma}, "
              f"{st.n_applied} applied steps); "
              f"[After] precision -- " + "  ".join(f"@{kv}: {after[kv]:.3%}" for kv in sorted(after)))

        path = kwargs.get("save_L_path")
        if path is not None:
            d, base = os.path.split(path)
            out = os.path.join(d, base[:-len(".npy")] + "_failed.npy")
            np.save(out, np.asarray(L))
            np.savez(out[:-len(".npy")] + ".npz",
                     reason=str(err), n_applied=st.n_applied, best_ewma=st.best_ewma,
                     val_iter_loss=np.array(st.log["loss"]),
                     val_iter_ewma=np.array(st.log["ewma"]),
                     val_iter_class_a=np.array(st.log["a"]),
                     val_iter_class_b=np.array(st.log["b"]))
            print(f"  [FAILED] saved L to {out}")
        return after

    def run_w(name, *args, **kwargs):
        reset()
        try:
            after, run_data = orig_run(name, *args, **kwargs)
        except module.SinkhornNotSinkhorning as e:
            if st.best_L is None:
                raise
            return failed_seed(name, kwargs, e), {}
        if st.hp is not None:
            bs = st.hp["batch"]
            print(f"  [ewma] alpha={ewma_alpha_for(bs):.4f}, log_every={log_every_for(bs)}, "
                  f"valid val samples {st.n_valid}/{st.n_applied}")
            if run_data:
                run_data.update(
                    val_iter_loss=np.array(st.log["loss"]),
                    val_iter_ewma=np.array(st.log["ewma"]),
                    val_iter_class_a=np.array(st.log["a"]),
                    val_iter_class_b=np.array(st.log["b"]),
                    ewma_alpha=np.array(ewma_alpha_for(bs)),
                    log_every=np.array(log_every_for(bs)),
                )
        return after, run_data

    module.sample_class_pair_with_within = sample_pair
    module.sample_validation_bank = sample_bank
    module.train_grads = train_grads_w
    module.apply_grads_checked = apply_w
    module.run_experiment = run_w

    if install_diag is not None:
        # wraps train_grads_w / run_w / the raw val loss, so it sits outside run_w (a
        # failed seed still saves its partial diagnostics) and sees train_grads once per
        # attempt. val_loss_w goes on top afterwards, so only the pass-through calls
        # (training-split diagnostic) reach its val-loss wrapper
        install_diag(module)
        pass_val["fn"] = module.validation_loss_contrastive
        if diag_dir is not None:
            inner_run = module.run_experiment

            def run_flagged(name, *args, **kwargs):
                out = inner_run(name, *args, **kwargs)
                if st.failed:
                    mt = re.match(r"^(.*) \(seed=(\d+)\)$", name)
                    model, seed = (mt.group(1), int(mt.group(2))) if mt else (name, kwargs.get("seed", 0))
                    src = os.path.join(diag_dir, f"{model}_seed{seed}.npz")
                    os.replace(src, src[:-len(".npz")] + "_failed.npz")
                return out

            module.run_experiment = run_flagged

    module.validation_loss_contrastive = val_loss_w
