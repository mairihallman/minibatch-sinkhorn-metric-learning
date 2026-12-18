"""
Patch run_experiment to stop training right after the last checkpoint.

Checkpoints are at multiples of the checkpoint interval (log_every applied updates)
and the best checkpoint is restored at the end, so later updates can never be selected.
If the update budget is smaller than log_every, all updates still run.

This gives the same selected L as a full run:
  - The update budget is untouched, so Adam's exponential learning-rate schedule is
    identical at every step that runs (lowering the budget would change it).
  - Batches are drawn sequentially, so every step up to the last checkpoint is the same.

Two things differ from a full run. First, run_data (and any per-step ot_diagnostics.py
logs) stops at the last checkpoint, so per-step arrays and update/skip counts exclude
the updates after it. Second, a SinkhornNotSinkhorning abort in those last updates
cannot happen. On AG News with 10 passes, this cuts 38 of 8,438 updates at batch size
32, 10 of 2,110 at 128, and 3 of 528 at 512.

Call install(ewma_selection) before ewma_selection.patch. Because ewma_selection.patch
re-execs run_experiment from the source file on disk (via inspect.getsourcelines), a
separate source patch would be overwritten. install() instead replaces
ewma_selection._patch_log_every so both edits go into a single exec.
"""

import inspect

_WHILE_OLD = (
    "    while n_updates_applied < n_updates and n_updates_attempted < max_attempts:\n"
)
_WHILE_NEW = (
    "    _n_stop = (n_updates // log_every) * log_every or n_updates   # last checkpoint\n"
    "    if _n_stop < n_updates:\n"
    '        print(f"  [stop_at_last_checkpoint] stopping at update {_n_stop}/{n_updates}")\n'
    "    while n_updates_applied < _n_stop and n_updates_attempted < max_attempts:\n"
)


def install(ewma_selection):
    old_lines = ewma_selection._LOG_EVERY_OLD, ewma_selection._LOG_EVERY_NEW

    def _patch_both(module):
        lines, start = inspect.getsourcelines(module.run_experiment)
        src = "".join(lines)
        for old in (old_lines[0], _WHILE_OLD):
            if src.count(old) != 1:
                raise RuntimeError(
                    f"expected exactly one {old.strip()!r} in run_experiment, "
                    f"found {src.count(old)}; metric_learning.py changed"
                )
        src = src.replace(old_lines[0], old_lines[1]).replace(_WHILE_OLD, _WHILE_NEW)
        # _WHILE_NEW adds 3 lines, so tracebacks below the loop are off by 3, oh well
        exec(
            compile("\n" * (start - 1) + src, module.__file__, "exec"), module.__dict__
        )

    ewma_selection._patch_log_every = _patch_both
