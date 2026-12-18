"""
Average the coupling diagnostics in the per-run .npz files from val_couplings.py.

Reads and writes in outputs/rq1_geometry/val_couplings/. Groups that don't exist are
skipped.

Outputs:
  per_run_val.csv                two rows per run: between-class and within-class.
                                 Averaged over comparisons in a draw, then draws.
  per_run_train.csv              same, for the training batches at the selected
                                 checkpoint. The plain_* columns were logged in
                                 training.
  rq1_table.csv                  averages over the 25 runs (5 models x 5 seeds) for each
                                 dataset and d_out
  sweep_eps_table_lr5e-3.csv     averages over the 300 runs for each epsilon
  sweep_eps_bs_table_lr5e-3.csv  same, for each epsilon and batch size (100 runs)
  audit.csv                      how closely each run reproduced the training values
  missing_runs.csv, errors.csv   only written if there are any

Usage:
  python experiments/rq1_geometry/aggregate.py
  python experiments/rq1_geometry/aggregate.py --groups rq1_ag rq1_db
"""

import argparse
import os
import re
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))

MODELS = ["word2vec", "glove", "fasttext", "mpnet", "bge"]
SEEDS = list(range(5))
RANKS = [0, 64, 128]

_SWEEP_ROOT_LR5E3 = os.path.join("outputs", "rq3", "sweep", "train")


def _parse_cell(name):
    m = re.match(r"eps([0-9.]+)_bs(\d+)_d(\d+)$", name)
    return float(m.group(1)), int(m.group(2)), int(m.group(3))


def _safe_float(d, key):
    """Read a float from the npz or return NaN if absent."""
    return float(d[key]) if key in d else np.nan


def _extract_per_run(path):
    """Read one per-run .npz. Returns (val_rows, train_rows, audit).

    val_rows and train_rows are lists of two dicts: between-class, then within-class.
    """
    d = np.load(path, allow_pickle=True)
    if d["solver"].item() not in (b"loss_solver", "loss_solver"):
        raise ValueError(f"expected loss_solver in {path}")
    cnames = [str(x) for x in d["comparison_names"]]
    is_between = np.array([n.startswith("between") for n in cnames])
    is_within = ~is_between

    n_draws = int(d["n_draws"])
    batch_size = int(d["batch_size"])
    epsilon = float(d["epsilon"])

    # val: costs, kls (R, N_cmp, 3); eps_eff (R, N_cmp)
    costs = d["costs"].astype(np.float64)
    kls = d["kls"].astype(np.float64)
    eps_e = d["eps_eff"].astype(np.float64)
    conv = d["converged"].astype(np.float64)

    tc_val = d["transport_costs"].astype(np.float64)

    # train bank at selected checkpoint
    tr_cost = d["train_cost_at_selected"].astype(np.float64)  # (N_cmp, 3)
    tr_kl = d["train_kl_at_selected"].astype(np.float64)
    tr_eps = d["train_eps_at_selected"].astype(np.float64)
    tr_names = [str(x) for x in d["train_pair_names"]]
    tr_is_between = np.array([n.startswith("between") for n in tr_names])
    tr_is_within = ~tr_is_between

    tr_tc = d["train_transport_cost_at_selected"].astype(np.float64)

    # plain-solver ot_diag values stored during training
    plain_tr_cost = d["train_stored_cost_ot_diag"].astype(np.float64)
    plain_tr_kl = d["train_stored_kl_ot_diag"].astype(np.float64)

    val_rows, train_rows = [], []

    for kind, v_mask, tr_mask in [
        ("between", is_between, tr_is_between),
        ("within", is_within, tr_is_within),
    ]:
        c_draw = costs[:, v_mask, :]  # (R, n_kind, 3)
        k_draw = kls[:, v_mask, :]
        e_draw = eps_e[:, v_mask]
        cv_draw = conv[:, v_mask, :]
        tc_draw = tc_val[:, v_mask, :]

        div_draw = c_draw[:, :, 0] - 0.5 * (
            c_draw[:, :, 1] + c_draw[:, :, 2]
        )  # (R, n_kind)
        ent_draw = e_draw * (
            k_draw[:, :, 0] - 0.5 * (k_draw[:, :, 1] + k_draw[:, :, 2])
        )

        # per-draw mean over comparisons of this kind -> (R,)
        m_cross = c_draw[:, :, 0].mean(1)
        m_selfx = c_draw[:, :, 1].mean(1)
        m_selfy = c_draw[:, :, 2].mean(1)
        m_kl_cross = k_draw[:, :, 0].mean(1)
        m_kl_selfx = k_draw[:, :, 1].mean(1)
        m_kl_selfy = k_draw[:, :, 2].mean(1)
        m_tc_cross = tc_draw[:, :, 0].mean(1)
        m_tc_selfx = tc_draw[:, :, 1].mean(1)
        m_tc_selfy = tc_draw[:, :, 2].mean(1)
        m_eps = e_draw.mean(1)
        m_div = div_draw.mean(1)
        m_ent = ent_draw.mean(1)
        m_max_kl = np.maximum(
            np.maximum(k_draw[:, :, 0], k_draw[:, :, 1]), k_draw[:, :, 2]
        ).max(1)
        m_conv_cross = cv_draw[:, :, 0].mean(1)
        m_conv_self = np.minimum(cv_draw[:, :, 1], cv_draw[:, :, 2]).mean(1)

        def stats(arr):
            """Mean and SD across draws."""
            return float(arr.mean()), float(arr.std(ddof=1) if len(arr) > 1 else 0.0)

        row = dict(kind=kind, n_draws=n_draws, batch_size=batch_size, epsilon=epsilon)
        for metric, arr in [
            ("reg_cross", m_cross),
            ("reg_self_x", m_selfx),
            ("reg_self_y", m_selfy),
            ("kl_cross", m_kl_cross),
            ("kl_self_x", m_kl_selfx),
            ("kl_self_y", m_kl_selfy),
            ("transport_cost_cross", m_tc_cross),
            ("transport_cost_self_x", m_tc_selfx),
            ("transport_cost_self_y", m_tc_selfy),
            ("sinkhorn_divergence", m_div),
            ("entropy_component", m_ent),
            ("epsilon", m_eps),
            ("max_kl", m_max_kl),
            ("conv_cross_frac", m_conv_cross),
            ("conv_self_frac", m_conv_self),
        ]:
            row[metric + "_mean"], row[metric + "_sd_draws"] = stats(arr)
        val_rows.append(row)

        # train: one observation, no draws, so SD is NaN
        tc = tr_cost[tr_mask]  # (n_kind, 3)
        tk = tr_kl[tr_mask]
        te = tr_eps[tr_mask]
        ttc = tr_tc[tr_mask]  # transport cost
        ptc = plain_tr_cost[tr_mask]  # plain solver
        ptk = plain_tr_kl[tr_mask]
        t_div = tc[:, 0] - 0.5 * (tc[:, 1] + tc[:, 2])
        t_ent = te * (tk[:, 0] - 0.5 * (tk[:, 1] + tk[:, 2]))
        t_max_kl = np.maximum(np.maximum(tk[:, 0], tk[:, 1]), tk[:, 2]).max()
        pt_div = ptc[:, 0] - 0.5 * (ptc[:, 1] + ptc[:, 2])

        trow = dict(kind=kind, n_draws=1, batch_size=batch_size, epsilon=epsilon)
        for metric, val in [
            ("reg_cross", tc[:, 0].mean()),
            ("reg_self_x", tc[:, 1].mean()),
            ("reg_self_y", tc[:, 2].mean()),
            ("kl_cross", tk[:, 0].mean()),
            ("kl_self_x", tk[:, 1].mean()),
            ("kl_self_y", tk[:, 2].mean()),
            ("transport_cost_cross", ttc[:, 0].mean()),
            ("transport_cost_self_x", ttc[:, 1].mean()),
            ("transport_cost_self_y", ttc[:, 2].mean()),
            ("sinkhorn_divergence", t_div.mean()),
            ("entropy_component", t_ent.mean()),
            ("epsilon", te.mean()),
            ("max_kl", t_max_kl),
            ("conv_cross_frac", np.nan),
            ("conv_self_frac", np.nan),
            # plain-solver versions, train only
            ("plain_reg_self_x", ptc[:, 1].mean()),
            ("plain_reg_self_y", ptc[:, 2].mean()),
            ("plain_kl_self_x", ptk[:, 1].mean()),
            ("plain_kl_self_y", ptk[:, 2].mean()),
            ("plain_sinkhorn_divergence", pt_div.mean()),
        ]:
            trow[metric + "_mean"] = float(val)
            trow[metric + "_sd_draws"] = np.nan
        train_rows.append(trow)

    audit = dict(
        repro_max_rel_dev_cost=float(d["repro_max_rel_dev_cost"]),
        repro_max_rel_dev_kl=float(d["repro_max_rel_dev_kl"]),
        repro_max_rel_dev_eps=float(d["repro_max_rel_dev_eps"]),
        n_draws=n_draws,
        check_b_parts_vs_loss_max_abs=_safe_float(d, "check_b_parts_vs_loss_max_abs"),
        check_b_parts_vs_loss_max_rel=_safe_float(d, "check_b_parts_vs_loss_max_rel"),
        check_c_between_abs=_safe_float(d, "check_c_between_abs"),
        check_c_between_rel=_safe_float(d, "check_c_between_rel"),
        check_c_within_abs=_safe_float(d, "check_c_within_abs"),
        check_c_within_rel=_safe_float(d, "check_c_within_rel"),
        check_d_selfx_cost_rel=_safe_float(d, "check_d_selfx_cost_rel"),
        check_d_selfy_cost_rel=_safe_float(d, "check_d_selfy_cost_rel"),
        check_d_selfx_kl_rel=_safe_float(d, "check_d_selfx_kl_rel"),
        check_d_selfy_kl_rel=_safe_float(d, "check_d_selfy_kl_rel"),
    )
    if "val_prec_repro" in d:
        audit["val_prec_repro"] = float(d["val_prec_repro"])
        audit["val_prec_logged"] = float(d["val_prec_logged"])

    return val_rows, train_rows, audit


def _collect_group(group, base, models, seeds, rank_or_cells):
    """Collect the results for one group.

    Returns five DataFrames: (val_df, train_df, audit_df, missing_df, error_df).
    """
    val_rows, train_rows, audit_rows = [], [], []
    missing_rows, error_rows = [], []

    if group in ("rq1_ag", "rq1_db"):
        ranks = rank_or_cells
        for rank in ranks:
            rank_dir = os.path.join(base, f"d_out{rank}")
            for model in models:
                for seed in seeds:
                    path = os.path.join(rank_dir, f"{model}_seed{seed}.npz")
                    err_path = os.path.join(rank_dir, f"{model}_seed{seed}.error")
                    if os.path.exists(err_path):
                        with open(err_path) as f:
                            error_rows.append(
                                dict(
                                    group=group,
                                    rank=rank,
                                    model=model,
                                    seed=seed,
                                    error=f.read().split("\n")[0],
                                )
                            )
                    if not os.path.exists(path):
                        missing_rows.append(
                            dict(group=group, rank=rank, model=model, seed=seed)
                        )
                        continue
                    vr, tr, ar = _extract_per_run(path)
                    for row in vr:
                        val_rows.append(
                            {
                                **dict(group=group, rank=rank, model=model, seed=seed),
                                **row,
                            }
                        )
                    for row in tr:
                        train_rows.append(
                            {
                                **dict(group=group, rank=rank, model=model, seed=seed),
                                **row,
                            }
                        )
                    audit_rows.append(
                        {**dict(group=group, rank=rank, model=model, seed=seed), **ar}
                    )
    else:
        for cell in sorted(rank_or_cells):
            eps, bs, dout = _parse_cell(cell)
            cell_dir = os.path.join(base, cell)
            for model in models:
                for seed in seeds:
                    path = os.path.join(cell_dir, f"{model}_seed{seed}.npz")
                    err_path = os.path.join(cell_dir, f"{model}_seed{seed}.error")
                    if os.path.exists(err_path):
                        with open(err_path) as f:
                            error_rows.append(
                                dict(
                                    group=group,
                                    cell=cell,
                                    eps=eps,
                                    bs=bs,
                                    d_out=dout,
                                    model=model,
                                    seed=seed,
                                    error=f.read().split("\n")[0],
                                )
                            )
                    if not os.path.exists(path):
                        missing_rows.append(
                            dict(
                                group=group,
                                cell=cell,
                                eps=eps,
                                bs=bs,
                                d_out=dout,
                                model=model,
                                seed=seed,
                            )
                        )
                        continue
                    vr, tr, ar = _extract_per_run(path)
                    for row in vr:
                        val_rows.append(
                            {
                                **dict(
                                    group=group,
                                    cell=cell,
                                    eps=eps,
                                    bs=bs,
                                    d_out=dout,
                                    model=model,
                                    seed=seed,
                                ),
                                **row,
                            }
                        )
                    for row in tr:
                        train_rows.append(
                            {
                                **dict(
                                    group=group,
                                    cell=cell,
                                    eps=eps,
                                    bs=bs,
                                    d_out=dout,
                                    model=model,
                                    seed=seed,
                                ),
                                **row,
                            }
                        )
                    audit_rows.append(
                        {
                            **dict(
                                group=group,
                                cell=cell,
                                eps=eps,
                                bs=bs,
                                d_out=dout,
                                model=model,
                                seed=seed,
                            ),
                            **ar,
                        }
                    )

    return (
        pd.DataFrame(val_rows),
        pd.DataFrame(train_rows),
        pd.DataFrame(audit_rows),
        pd.DataFrame(missing_rows),
        pd.DataFrame(error_rows),
    )


def _mean_std_se(arr):
    """Return (mean, std, se) across runs."""
    arr = np.asarray(arr, dtype=float)
    n = len(arr)
    mean = float(np.mean(arr))
    if n > 1:
        std = float(np.std(arr, ddof=1))
        return mean, std, std / np.sqrt(n)
    return mean, np.nan, np.nan


DIAG_COLS = [
    "reg_cross",
    "reg_self_x",
    "reg_self_y",
    "kl_cross",
    "kl_self_x",
    "kl_self_y",
    "transport_cost_cross",
    "transport_cost_self_x",
    "transport_cost_self_y",
    "sinkhorn_divergence",
    "entropy_component",
    "epsilon",
    "max_kl",
    "conv_cross_frac",
    "conv_self_frac",
]

# plain-solver columns, train side only
PLAIN_TRAIN_COLS = [
    "plain_reg_self_x",
    "plain_reg_self_y",
    "plain_kl_self_x",
    "plain_kl_self_y",
    "plain_sinkhorn_divergence",
]


def _add_diag_stats(row, gv, gt, prefix_v="val_", prefix_t="train_"):
    """Add the mean, SD and SE across runs to row, for val and train.

    The val KL columns also get the max over runs.
    """
    for col in DIAG_COLS:
        m, s, se = _mean_std_se(gv[col + "_mean"])
        row[f"{prefix_v}{col}_mean"] = m
        row[f"{prefix_v}{col}_std"] = s
        row[f"{prefix_v}{col}_se"] = se
        m, s, se = _mean_std_se(gt[col + "_mean"])
        row[f"{prefix_t}{col}_mean"] = m
        row[f"{prefix_t}{col}_std"] = s
        row[f"{prefix_t}{col}_se"] = se

    # overall conv = average of cross and self fractions
    conv_all = (gv["conv_cross_frac_mean"] + gv["conv_self_frac_mean"]) / 2
    (
        row["val_conv_all_frac_mean"],
        row["val_conv_all_frac_std"],
        row["val_conv_all_frac_se"],
    ) = _mean_std_se(conv_all)

    # max over runs of per-run mean KL, per coupling
    for col in ["kl_cross", "kl_self_x", "kl_self_y", "max_kl"]:
        row[f"val_{col}_max_over_runs"] = float(gv[col + "_mean"].max())

    for col in PLAIN_TRAIN_COLS:
        if col + "_mean" in gt.columns:
            m, s, se = _mean_std_se(gt[col + "_mean"])
            row[f"{prefix_t}{col}_mean"] = m
            row[f"{prefix_t}{col}_std"] = s
            row[f"{prefix_t}{col}_se"] = se


def _rq1_table(val_df, train_df):
    """One row per dataset, d_out and comparison type (25 runs each)."""
    rows = []
    for (group, rnk, kind), gv in val_df.groupby(["group", "rank", "kind"], sort=False):
        dataset = "ag" if group == "rq1_ag" else "db"
        gt = train_df[
            (train_df["group"] == group)
            & (train_df["rank"] == rnk)
            & (train_df["kind"] == kind)
        ]
        row = dict(dataset=dataset, rank=rnk, kind=kind, n_runs=len(gv))
        _add_diag_stats(row, gv, gt)
        rows.append(row)
    return pd.DataFrame(rows)


def _sweep_eps_table(val_df, train_df):
    """One row per epsilon and comparison type (300 runs each)."""
    rows = []
    for (eps, kind), gv in val_df.groupby(["eps", "kind"], sort=True):
        gt = train_df[(train_df.eps == eps) & (train_df.kind == kind)]
        row = dict(eps=eps, kind=kind, n_runs=len(gv))
        _add_diag_stats(row, gv, gt)
        rows.append(row)
    return pd.DataFrame(rows)


def _sweep_bs_table(val_df, train_df):
    """One row per epsilon, batch size and comparison type (100 runs each)."""
    rows = []
    for (eps, bs, kind), gv in val_df.groupby(["eps", "bs", "kind"], sort=True):
        gt = train_df[
            (train_df.eps == eps) & (train_df.bs == bs) & (train_df.kind == kind)
        ]
        row = dict(eps=eps, bs=bs, kind=kind, n_runs=len(gv))
        _add_diag_stats(row, gv, gt)
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--groups",
        nargs="+",
        default=["rq1_ag", "rq1_db", "sweep_ag"],
        choices=["rq1_ag", "rq1_db", "sweep_ag"],
    )
    parser.add_argument("--models", nargs="+", default=MODELS)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    args = parser.parse_args()

    base = os.path.join("outputs", "rq1_geometry", "val_couplings")
    out_dir = os.path.join(base)
    os.makedirs(out_dir, exist_ok=True)

    all_val, all_train, all_audit = [], [], []
    all_missing, all_errors = [], []

    for group in args.groups:
        group_base = os.path.join(base, group)
        if not os.path.isdir(group_base):
            print(f"[skip] {group_base} does not exist")
            continue

        if group in ("rq1_ag", "rq1_db"):
            rank_or_cells = [
                d for d in RANKS if os.path.isdir(os.path.join(group_base, f"d_out{d}"))
            ]
        else:
            # union w/ training cells so val cells still count if the training grid is incomplete
            source = _SWEEP_ROOT_LR5E3
            rank_or_cells = set(os.listdir(group_base))
            if os.path.isdir(source):
                rank_or_cells.update(os.listdir(source))
            rank_or_cells = [
                c for c in rank_or_cells if re.fullmatch(r"eps[0-9.]+_bs\d+_d\d+", c)
            ]

        val_df, train_df, audit_df, missing_df, error_df = _collect_group(
            group, group_base, args.models, args.seeds, rank_or_cells
        )
        if not missing_df.empty:
            all_missing.append(missing_df)
        if not error_df.empty:
            all_errors.append(error_df)
        if val_df.empty:
            print(f"[skip] no results found in {group_base}")
            continue
        all_val.append(val_df)
        all_train.append(train_df)
        all_audit.append(audit_df)
        print(f"  {group}: {len(val_df) // 2} runs, {len(audit_df)} audit rows")

    if all_missing:
        missing_full = pd.concat(all_missing, ignore_index=True)
        missing_full.to_csv(os.path.join(out_dir, "missing_runs.csv"), index=False)
        print(f"Missing runs: {len(missing_full)} (wrote missing_runs.csv)")
    else:
        print("No missing runs.")

    if all_errors:
        errors_full = pd.concat(all_errors, ignore_index=True)
        errors_full.to_csv(os.path.join(out_dir, "errors.csv"), index=False)
        print(f"Errored runs: {len(errors_full)} (wrote errors.csv)")

    if not all_val:
        print("No results found.")
        return

    val_full = pd.concat(all_val, ignore_index=True)
    train_full = pd.concat(all_train, ignore_index=True)
    audit_full = pd.concat(all_audit, ignore_index=True)

    val_full.to_csv(
        os.path.join(out_dir, "per_run_val.csv"), index=False, float_format="%.8g"
    )
    train_full.to_csv(
        os.path.join(out_dir, "per_run_train.csv"), index=False, float_format="%.8g"
    )
    audit_full.to_csv(
        os.path.join(out_dir, "audit.csv"), index=False, float_format="%.8g"
    )
    print(f"Wrote per_run_val.csv ({len(val_full)} rows)")

    rq1_val = val_full[val_full.group.isin(["rq1_ag", "rq1_db"])]
    rq1_train = train_full[train_full.group.isin(["rq1_ag", "rq1_db"])]
    if not rq1_val.empty:
        rq1_tbl = _rq1_table(rq1_val, rq1_train)
        rq1_tbl.to_csv(
            os.path.join(out_dir, "rq1_table.csv"), index=False, float_format="%.8g"
        )
        print(f"Wrote rq1_table.csv ({len(rq1_tbl)} rows)")

    sw_group = "sweep_ag"
    sw_val = val_full[val_full.group == sw_group]
    sw_train = train_full[train_full.group == sw_group]
    if not sw_val.empty:
        sw_tbl = _sweep_eps_table(sw_val, sw_train)
        expected = 300
        for _, row in sw_tbl.iterrows():
            n = int(row["n_runs"])
            flag = "" if n == expected else f"  *** expected {expected}"
            print(f"  {sw_group} eps={row['eps']} {row['kind']}: n_runs={n}{flag}")
        suffix = "lr5e-3"
        fname = f"sweep_eps_table_{suffix}.csv"
        sw_tbl.to_csv(os.path.join(out_dir, fname), index=False, float_format="%.8g")
        print(f"Wrote {fname} ({len(sw_tbl)} rows)")

        bs_tbl = _sweep_bs_table(sw_val, sw_train)
        bs_fname = f"sweep_eps_bs_table_{suffix}.csv"
        bs_tbl.to_csv(os.path.join(out_dir, bs_fname), index=False, float_format="%.8g")
        print(f"Wrote {bs_fname} ({len(bs_tbl)} rows)")


if __name__ == "__main__":
    main()
