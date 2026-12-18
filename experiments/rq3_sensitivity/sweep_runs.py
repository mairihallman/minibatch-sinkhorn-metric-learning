"""Summarize training runs for the AG News sweep and iteration-limit reruns.

Writes four CSVs to --out_dir: run_level.csv has every discovered run (including
incomplete ones), convergence_by_eps.csv summarizes convergence of complete runs by eps,
pr_by_eps.csv gives the median participation ratio by d_out, model and eps, and
pr_by_batch.csv gives it by d_out, model and batch size for eps >= 0.5.

Use --no_diag for reruns without ot_diag. pr_by_eps.csv and pr_by_batch.csv use the
singular values logged in ot_diag, so they contain only headers with --no_diag; the
participation ratio of the saved matrix L (pr_L) is still in run_level.csv.
"""

import argparse
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import glob
import re
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))

MODELS = ["word2vec", "glove", "fasttext", "mpnet", "bge"]


def parse_cell(name):
    m = re.match(r"eps([0-9.e+-]+)_bs(\d+)_d(\d+)$", name)
    return float(m.group(1)), int(m.group(2)), int(m.group(3))


def one_run(args):
    base, cell, model, seed, no_diag = args
    eps, bs, d = parse_cell(cell)
    r = dict(cell=cell, eps=eps, bs=bs, d_out=d, model=model, seed=seed)
    p_run = f"{base}/{cell}/run_data/{model}_seed{seed}.npz"
    p_diag = f"{base}/{cell}/ot_diag/{model}_seed{seed}.npz"
    p_L = f"{base}/{cell}/saved_metrics/{model}_seed{seed}.npy"
    r["has_run_data"], r["has_ot_diag"], r["has_L"] = (
        os.path.exists(p) for p in (p_run, p_diag, p_L)
    )
    r["has_failed_files"] = (
        len(glob.glob(f"{base}/{cell}/*/{model}_seed{seed}_failed.*")) > 0
    )
    if not (r["has_run_data"] and (no_diag or r["has_ot_diag"]) and r["has_L"]):
        return r
    z = np.load(p_run, allow_pickle=True)
    for k in (
        "n_updates_target",
        "n_updates_attempted",
        "n_updates_applied",
        "n_updates_skipped",
        "n_val_checks_invalid",
        "sinkhorn_max_iter",
    ):
        r[k] = int(z[k])
    r["log_every"] = int(z["log_every"])
    # one val sample per applied update; rejected = non-finite val_iter_loss
    vil = np.asarray(z["val_iter_loss"], float)
    r["val_total"] = int(vil.size)
    r["val_rejected"] = int((~np.isfinite(vil)).sum())
    # first finite minimum of the checkpoint ewma
    vals, vups = np.asarray(z["val_loss"], float), np.asarray(z["val_updates"], int)
    finite = np.isfinite(vals)
    vi = int(np.flatnonzero(finite)[np.argmin(vals[finite])])
    sup = int(vups[vi])
    tu, tc = (
        np.asarray(z["train_updates"], int),
        np.asarray(z["train_applied_cum"], int),
    )
    hit = np.flatnonzero(tu == sup)
    r["selected_update"] = sup
    r["selected_applied_cum"] = int(tc[hit[-1]]) if hit.size else 0
    r["selected_frac"] = r["selected_applied_cum"] / r["n_updates_target"]
    r["selected_frac_update_over_target"] = sup / r["n_updates_target"]
    # should agree with the invalid-masked argmin
    vl = np.where(np.asarray(z["val_valid"]) > 0, vals, np.inf)
    r["selection_agrees_extract"] = bool(int(np.argmin(vl)) == vi)
    r["selected_is_last"] = bool(
        int(vups[np.nanargmin(vals)]) == int(np.asarray(z["eval_updates"])[-1])
    )
    r["selected_is_last_val_index"] = bool(vi == len(vups) - 1)
    eu = np.asarray(z["eval_updates"], int)
    ei = np.flatnonzero(eu == sup)
    assert len(ei) == 1, (cell, model, seed)
    ei = int(ei[0])
    r["eval_converged_sel"] = float(np.asarray(z["eval_converged"], float)[ei])
    r["n_eval_ckpts"] = int(len(eu))
    names = ("between_cross", "between_self", "within_cross", "within_self")
    c = np.stack(
        [np.asarray(z[f"train_{n}_conv"], float) for n in names], axis=1
    )  # (attempts, 4)
    app = np.asarray(z["train_applied"]) > 0
    r["n_attempt_rows"], r["n_applied_rows"] = int(len(app)), int(app.sum())
    ca = c[app]
    (
        r["conv_between_cross"],
        r["conv_between_self"],
        r["conv_within_cross"],
        r["conv_within_self"],
    ) = (float(ca[:, j].mean()) for j in range(4))
    r["conv_self"] = 0.5 * (
        r["conv_between_self"] + r["conv_within_self"]
    )  # 4 + 4 self solves, equal weight
    flat = (
        2 * ca[:, 0] + 4 * ca[:, 1] + 2 * ca[:, 2] + 4 * ca[:, 3]
    ) / 12  # the 12-solve gate
    r["conv_flat_mean"] = float(flat.mean())
    r["conv_flat_min_step"] = float(flat.min())
    r["conv_all12_frac"] = float(np.mean(np.all(ca == 1.0, axis=1)))
    r["conv_flat_frac_eq1"] = float(np.mean(flat == 1.0))
    r["conv_any_unconverged_frac"] = float(np.mean(np.any(ca < 1.0, axis=1)))
    # same on all attempts (identical when nothing was skipped)
    fa = (2 * c[:, 0] + 4 * c[:, 1] + 2 * c[:, 2] + 4 * c[:, 3]) / 12
    r["conv_flat_mean_allattempts"] = float(fa.mean())
    r["conv_all12_frac_allattempts"] = float(np.mean(np.all(c == 1.0, axis=1)))
    tw = np.asarray(z["train_within"], float)
    twa = tw[app]
    j = int(np.nanargmin(twa))
    r["within_min"] = float(twa[j])
    r["within_min_attempt"] = int(tu[app][j])
    r["within_n_lt_1e-5"] = int((twa < 1e-5).sum())
    r["within_n_lt_1e-4"] = int((twa < 1e-4).sum())
    r["within_n_le_1e-6"] = int((twa <= 1e-6).sum())
    r["within_n_nonfinite"] = int((~np.isfinite(twa)).sum())
    r["within_min_allattempts"] = float(np.nanmin(tw))
    r["within_n_lt_1e-5_allattempts"] = int((tw < 1e-5).sum())
    # PR of the selected checkpoint (from ot_diag) and of the saved L
    if no_diag:
        r["pr_diag"] = np.nan
    else:
        d = np.load(p_diag)
        assert d["sv"].shape[0] == len(eu)
        s = np.asarray(d["sv"][ei], float)  # float32 sv -> float64
        w = s * s
        r["pr_diag"] = float(w.sum() ** 2 / (w * w).sum())
    L = np.load(p_L)
    sL = np.linalg.svd(np.asarray(L, dtype=np.float64), compute_uv=False)
    wL = sL**2
    r["pr_L"] = float(wL.sum() ** 2 / (wL**2).sum())
    r["L_rows"], r["L_cols"] = L.shape
    if no_diag:
        r["sv_len"] = r["sv_frob_rel_err"] = np.nan
    else:
        r["sv_len"] = len(s)
        r["sv_frob_rel_err"] = float(abs(w.sum() - wL.sum()) / wL.sum())
    return r


def save_csvs(df: pd.DataFrame, out_dir: Path) -> None:
    df10 = df[df["eps"] >= 0.5]

    rows_eps = []
    for d_out in sorted(df["d_out"].unique()):
        for name in df["model"].unique():
            sub = df[(df["d_out"] == d_out) & (df["model"] == name)]
            for eps_val, grp in sub.groupby("eps"):
                rows_eps.append(
                    dict(
                        d_out=d_out,
                        model=name,
                        eps=float(eps_val),
                        n_runs=len(grp),
                        median_pr=float(np.median(grp["pr_diag"])),
                    )
                )
    csv_eps = pd.DataFrame(
        rows_eps, columns=["d_out", "model", "eps", "n_runs", "median_pr"]
    )
    csv_eps.to_csv(out_dir / "pr_by_eps.csv", index=False)
    print(f"CSV:  {out_dir / 'pr_by_eps.csv'}  ({len(csv_eps)} rows)")

    rows_bs = []
    for d_out in sorted(df["d_out"].unique()):
        for name in df["model"].unique():
            sub = df10[(df10["d_out"] == d_out) & (df10["model"] == name)]
            for bs_val, grp in sub.groupby("bs"):
                rows_bs.append(
                    dict(
                        d_out=d_out,
                        model=name,
                        bs=int(bs_val),
                        n_runs=len(grp),
                        median_pr=float(np.median(grp["pr_diag"])),
                    )
                )
    csv_bs = pd.DataFrame(
        rows_bs, columns=["d_out", "model", "bs", "n_runs", "median_pr"]
    )
    csv_bs.to_csv(out_dir / "pr_by_batch.csv", index=False)
    print(f"CSV:  {out_dir / 'pr_by_batch.csv'}  ({len(csv_bs)} rows)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train_dir", type=Path, default="outputs/rq3/sweep/train")
    parser.add_argument("--out_dir", type=Path, default="outputs/rq3/summaries")
    parser.add_argument("--processes", type=int, default=1)
    parser.add_argument(
        "--no_diag",
        action="store_true",
        help="Skip ot_diag for iteration-limit reruns.",
    )
    args = parser.parse_args()
    base, OUT = args.train_dir, args.out_dir
    cells = [
        p.name
        for p in base.iterdir()
        if p.is_dir() and re.fullmatch(r"eps[0-9.e+-]+_bs\d+_d\d+", p.name)
    ]
    jobs = []
    # keep full rank last within each epsilon and batch size
    for cell in sorted(
        cells, key=lambda c: (*parse_cell(c)[:2], parse_cell(c)[2] or np.inf)
    ):
        runs = set()
        for folder in ("run_data", "saved_metrics", "ot_diag"):
            if args.no_diag and folder == "ot_diag":
                continue
            for p in (base / cell / folder).glob("*_seed*"):
                m = re.fullmatch(r"(.+)_seed(\d+)(?:_failed)?\.(?:npz|npy)", p.name)
                if m:
                    runs.add((m.group(1), int(m.group(2))))
        for model in MODELS + sorted({m for m, s in runs} - set(MODELS)):
            for seed in sorted(s for m, s in runs if m == model):
                jobs.append((base, cell, model, seed, args.no_diag))
    print("cells", len(cells), "runs", len(jobs))
    if not jobs:
        parser.error(f"no sweep runs found in {base}")
    if args.processes == 1:
        rows = [one_run(job) for job in jobs]
    else:
        with Pool(args.processes) as pool:
            rows = pool.map(one_run, jobs, chunksize=8)
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(f"{OUT}/run_level.csv", index=False)
    ok = df[df.has_run_data & (args.no_diag | df.has_ot_diag) & df.has_L].copy()
    print(
        "complete",
        len(ok),
        "incomplete",
        len(df) - len(ok),
        "with failed files",
        df.has_failed_files.sum(),
    )
    if ok.empty:
        parser.error("no complete runs found")

    def b_block(g):
        return pd.Series(
            dict(
                n_runs=len(g),
                between_cross_pct=100 * g.conv_between_cross.mean(),
                within_cross_pct=100 * g.conv_within_cross.mean(),
                self_pct=100 * g.conv_self.mean(),
                between_self_pct=100 * g.conv_between_self.mean(),
                within_self_pct=100 * g.conv_within_self.mean(),
                all12_pct=100 * g.conv_all12_frac.mean(),
                any_unconverged_pct=100 * g.conv_any_unconverged_frac.mean(),
                flat_mean_pct=100 * g.conv_flat_mean.mean(),
                selected_ckpt_pct=100 * g.eval_converged_sel.mean(),
                selected_ckpt_all_converged_run_share_pct=100
                * (g.eval_converged_sel == 1.0).mean(),
                min_run_flat_mean=float(g.conv_flat_mean.min()),
                min_step_flat=float(g.conv_flat_min_step.min()),
                max_abs_diff_applied_vs_allattempts=float(
                    (g.conv_flat_mean - g.conv_flat_mean_allattempts).abs().max()
                ),
            )
        )

    tb = ok.groupby(["eps"]).apply(b_block, include_groups=False).reset_index()
    tb.to_csv(f"{OUT}/convergence_by_eps.csv", index=False)

    # read the csv back so the medians use exactly the saved values
    df = pd.read_csv(OUT / "run_level.csv")
    save_csvs(df[df.pr_diag.notna()], OUT)


if __name__ == "__main__":
    main()
