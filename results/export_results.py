#!/usr/bin/env python
"""Build the derived tables in results/ from experiment outputs (see README.md).

Run from the repo root (see RUNNING.md, "8. Result tables"). For downstream, sweep and
maxiter, default inputs follow the outputs/ layout from RUNNING.md. All subcommands
write to outputs/export/ by default so the included tables are not overwritten.

  downstream    select rows from the per-model curve, summary and bootstrap CSVs,
                combine the peak-kNN CSVs, and add configuration columns. Values are
                copied as text.
  sweep         write sweep_runs.csv (column subset of run_level.csv from
                experiments/rq3_sensitivity/sweep_runs.py) and sweep_scalars.csv (from
                sweep_scalars.py with n_probe_refits added).
  maxiter       write maxiter5000_runs.csv (same column subset for the 5,000-iteration
                reruns), paired_seed_diffs.csv (from paired_seed_diffs.py) and its
                summary.
  probe_refits  combine per-task A/B probe-refit CSVs (not included in the repo) into
                probe_refits.csv. Keeps both capped and uncapped fits.

--probe_refits (sweep, maxiter) and --refit_dirs (downstream) replace probe fits that
hit the original 1,000-iteration L-BFGS limit. Leave them unset for fresh runs (see
RUNNING.md, "Probe fits").

In downstream, input directory options take {dataset} (ag_news), {ds} (ag) and {d_out}.

Example:
  python results/export_results.py downstream
  python results/export_results.py probe_refits --tasks refits/
"""

import argparse
import csv
import glob
import os
import time

import numpy as np

MODELS = ("word2vec", "glove", "fasttext", "mpnet", "bge")
DATASETS = {"ag_news": "ag", "dbpedia_14": "db"}
D_OUTS = ("64", "128", "0")
R_TRAIN = {"ag_news": 30000, "dbpedia_14": 40000}   # per-class count in train
R_WITHIN = {"ag_news": 1899, "dbpedia_14": 4999}    # per-class count in test, minus the query
DEPTHS = (1, 5, 10, 50, 100, 500, 1000)             # plus the last depth of each curve
KNN_MAX_K = 1000

TRAIN_REF = ("knn", "precision", "map")
WITHIN = ("precision_within_split", "map_within_split")
SCALARS = ("cluster_acc", "ari", "probe_acc", "probe_macro_f1")
PROBE = ("probe_acc", "probe_macro_f1")

# baseline probe fits that hit the 1000-iteration L-BFGS cap, all fasttext
CAPPED_BASELINES = {("ag_news", "64"): ("pca",),
                    ("ag_news", "128"): ("pca", "lmnn"),
                    ("dbpedia_14", "64"): ("pca",)}
CAP = 1000

_bwlimit = 0.0   # MiB/s, 0 = off


def _lines(path):
    """Lines of a text file, optionally throttled."""
    t0, n = time.time(), 0
    with open(path, newline="") as f:
        for line in f:
            n += len(line)
            if _bwlimit and n >= 2 ** 20:
                time.sleep(max(0.0, n / 2 ** 20 / _bwlimit - (time.time() - t0)))
                t0, n = time.time(), 0
            yield line.rstrip("\r\n")


def _read(path):
    return list(csv.DictReader(_lines(path)))


def _write(path, fields, rows):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path} ({len(rows)} rows)")


def _depths(last):
    return {str(k) for k in (*DEPTHS, last) if k <= last}


def _last_k(metric, dataset):
    if metric == "knn":
        return KNN_MAX_K
    return R_WITHIN[dataset] if metric in WITHIN else R_TRAIN[dataset]


def _bootstrap_rows(path, dataset, metrics, quantities):
    """Bootstrap rows for these metrics/quantities at the exported depths."""
    it = _lines(path)
    fields = next(it).split(",")
    keep = {m: _depths(_last_k(m, dataset)) if m in TRAIN_REF + WITHIN else {""} for m in metrics}
    rows = []
    for line in it:
        _, metric, k, quantity, _ = line.split(",", 4)   # these files are big, parse only the hits
        if metric in keep and k in keep[metric] and quantity in quantities:
            rows.append(dict(zip(fields, line.split(","))))
    return fields, rows


def _one(rows, **key):
    hit = [r for r in rows if all(r[k] == v for k, v in key.items())]
    assert len(hit) == 1, (key, len(hit))
    return hit[0]


def downstream(a):
    absolute, baselines, kernels = [], [], []
    peaks = {"baselines": [], "lda": [], "kernels": []}
    for dataset, ds in DATASETS.items():
        for d in D_OUTS:
            fmt = dict(dataset=dataset, ds=ds, d_out=d)
            dirs = {k: getattr(a, k).format(**fmt)
                    for k in ("parent", "within", "lda", "linear", "gaussian", "peak", "peak_kernels")}
            for m in MODELS:
                cfg = dict(dataset=dataset, d_out=d, model=m)
                print(f"{dataset} d_out={d} {m}", flush=True)
                capped = CAPPED_BASELINES.get((dataset, d), ()) if m == "fasttext" and a.refit_dirs else ()
                refit = None
                if capped:
                    refit = sorted(glob.glob(a.refit_dirs.format(**fmt)))[0]

                # absolute values
                for metric in TRAIN_REF + WITHIN:
                    src = "within" if metric in WITHIN else "parent"
                    curve = {r["k"]: r for r in _read(f"{dirs[src]}/{m}_{metric}_curve.csv")}
                    lda = {r["k"]: r for r in _read(f"{dirs['lda']}/{m}_{metric}_curve.csv")}
                    for k in sorted(_depths(_last_k(metric, dataset)), key=int):
                        absolute.append(dict(cfg, metric=metric, k=k, lda=lda[k]["lda"], probe_refit="",
                                             **{c: curve[k][c] for c in ("full_rank", "pca", "lmnn", "learned_mean", "learned_std")}))
                summary = _read(f"{dirs['parent']}/summary_metrics_{m}.csv")
                summary_ws = _read(f"{dirs['within']}/summary_metrics_{m}.csv")
                summary_lda = _read(f"{dirs['lda']}/summary_metrics_{m}.csv")
                summary_refit = _read(f"{refit}/summary_metrics_{m}.csv") if capped else None
                for metric in ("cluster_acc", "nmi", "ari", "probe_acc", "probe_macro_f1"):
                    row = _one(summary_ws if metric == "nmi" else summary, model=m, metric=metric)
                    row = {c: row[c] for c in ("k", "full_rank", "pca", "lmnn", "learned_mean", "learned_std")}
                    if capped and metric in PROBE:
                        new = _one(summary_refit, model=m, metric=metric)
                        assert all(row[c] == new[c] for c in row if c not in capped), (cfg, metric)
                        row.update({c: new[c] for c in capped})
                    absolute.append(dict(cfg, metric=metric, lda=_one(summary_lda, model=m, metric=metric)["lda"],
                                         probe_refit=";".join(capped) if metric in PROBE else "", **row))

                # learned - baseline, with intervals
                q = ("learned", "delta_full", "delta_pca", "delta_lmnn")
                nmi_file = f"{dirs['parent']}/{m}_nmi_bootstrap_ci.csv"   # some evals write nmi to a separate file
                in_parent = TRAIN_REF + SCALARS + (() if os.path.exists(nmi_file) else ("nmi",))
                fields, rows = _bootstrap_rows(f"{dirs['parent']}/{m}_bootstrap_ci.csv", dataset, in_parent, q)
                if capped:
                    _, new_rows = _bootstrap_rows(f"{refit}/{m}_bootstrap_ci.csv", dataset, PROBE, q)
                    swap = {f"delta_{b}" for b in capped}
                    for i, r in enumerate(rows):
                        if r["metric"] in PROBE:
                            new = _one(new_rows, metric=r["metric"], quantity=r["quantity"])
                            assert r["quantity"] in swap or new == r, (cfg, r["metric"], r["quantity"])
                            rows[i] = dict(new, probe_refit=1 if r["quantity"] in swap else "")
                if os.path.exists(nmi_file):
                    rows += _bootstrap_rows(nmi_file, dataset, ("nmi",), q)[1]
                rows += _bootstrap_rows(f"{dirs['within']}/{m}_bootstrap_ci.csv", dataset, WITHIN, q)[1]
                rows += _bootstrap_rows(f"{dirs['lda']}/{m}_bootstrap_ci.csv", dataset,
                                        TRAIN_REF + WITHIN + SCALARS + ("nmi",), ("delta_lda",))[1]
                baselines += [dict({"probe_refit": ""}, **cfg_row) for cfg_row in
                              (dict(dataset=dataset, d_out=d, **r) for r in rows)]

                # kernel - OT, with intervals
                for kernel, quantities in (("linear", ("learned", "delta_ot")),
                                           ("gaussian", ("learned", "delta_sinkhorn", "delta_centroid"))):
                    _, rows = _bootstrap_rows(f"{dirs[kernel]}/{m}_bootstrap_ci.csv", dataset,
                                              TRAIN_REF + WITHIN + SCALARS + ("nmi",), quantities)
                    kernels += [dict(dataset=dataset, d_out=d, kernel=kernel, **r) for r in rows]

                for name, folder in (("baselines", "peak"), ("lda", "lda"), ("kernels", "peak_kernels")):
                    for r in _read(f"{dirs[folder]}/{m}_knn_best_k.csv"):
                        peaks[name].append(dict(dataset=dataset, **r))

    out = a.out_dir
    _write(f"{out}/absolute_performance.csv",
           ["dataset", "d_out", "model", "metric", "k", "full_rank", "pca", "lmnn", "lda", "learned_mean",
            "learned_std", "probe_refit"], absolute)
    _write(f"{out}/ot_vs_baselines.csv", ["dataset", "d_out", *fields, "probe_refit"], baselines)
    _write(f"{out}/kernels_vs_ot.csv", ["dataset", "d_out", "kernel", *fields], kernels)
    for name, rows in peaks.items():
        rows = [dict(r, d_out=r["d_out"]) for r in rows]
        _write(f"{out}/peak_knn_{name}.csv", list(rows[0]), rows)


REFIT_FIELDS = ["group", "dataset", "cell", "model", "d_out", "arm", "iter_A", "error_A", "acc_A", "f1_A",
                "iter_B", "error_B", "acc_B", "f1_B", "limit_B", "converged_B", "reported_fit"]


def probe_refits(a):
    """Fit A uses an L-BFGS limit of 1,000 and fit B starts from the same point with
    limit 20,000 (100,000 for --extended). Keeps uncapped fits because they are needed
    for the seed mean."""
    extended = {os.path.basename(p): p for p in a.extended}
    rows = []
    paths = [p for pattern in a.tasks for p in glob.glob(os.path.join(pattern, "*.csv"))]
    for path in sorted(paths, key=lambda p: int(os.path.basename(p)[:-4])):
        task = _read(path)
        limit = 20000
        if os.path.basename(path) in extended:
            new = _read(extended[os.path.basename(path)])
            assert [(r["arm"], r["iter_A"], r["f1_A"]) for r in new] == [(r["arm"], r["iter_A"], r["f1_A"]) for r in task]
            task, limit = new, 100000
        if not all(r["repro_ok"] == "1" for r in task):   # fit A must reproduce the stored evaluation
            print(f"skipping {path}: fit A does not reproduce the stored values")
            continue
        for r in task:
            capped = int(r["iter_A"]) >= CAP
            assert capped or (r["f1_A"], r["acc_A"]) == (r["f1_B"], r["acc_B"]), (path, r["arm"])
            rows.append(dict({c: r[c] for c in REFIT_FIELDS if c in r}, limit_B=limit,
                             reported_fit="B" if capped else "A"))
    _write(f"{a.out_dir}/probe_refits.csv", REFIT_FIELDS, rows)


def _reported_f1(path, group):
    """{(cell, model): {seed: (fit A macro-F1, reported macro-F1, refitted)}}"""
    out = {}
    for r in _read(path):
        if r["group"].startswith(group) and r["arm"].startswith("seed"):
            B = r["reported_fit"] == "B"
            out.setdefault((r["cell"], r["model"]), {})[int(r["arm"][4:])] = (
                float(r["f1_A"]), float(r["f1_B"] if B else r["f1_A"]), B)
    return out


RUN_FIELDS = ["cell", "eps", "bs", "d_out", "model", "seed", "n_updates_target", "n_updates_applied",
              "n_updates_skipped", "val_total", "val_rejected", "selected_update", "selected_is_last",
              "eval_converged_sel", "conv_between_cross", "conv_between_self", "conv_within_cross",
              "conv_within_self", "conv_self", "conv_flat_mean", "conv_all12_frac", "within_min",
              "pr_diag", "pr_L"]


def sweep(a):
    runs = [r for r in _read(a.runs) if r.get("set", a.run_set) == a.run_set]
    _write(f"{a.out_dir}/sweep_runs.csv", RUN_FIELDS, [{c: r[c] for c in RUN_FIELDS} for r in runs])

    rows = _read(a.scalars)
    refits = _reported_f1(a.probe_refits, "sweep") if a.probe_refits else {}
    for r in rows:
        r["n_probe_refits"] = 0
        f1 = refits.pop((r["cell"], r["model"]), None)
        if f1 is None:
            continue
        seeds = sorted(f1)
        assert np.array([f1[s][0] for s in seeds]).mean() == float(r["probe_macro_f1"]), (r["cell"], r["model"])
        f1_new = np.array([f1[s][1] for s in seeds])
        r.update(probe_macro_f1=repr(float(f1_new.mean())), probe_macro_f1_sd=repr(float(f1_new.std())),
                 n_probe_refits=sum(f1[s][2] for s in seeds))
    assert not refits, f"refits without a sweep row: {sorted(refits)[:3]}"
    _write(f"{a.out_dir}/sweep_scalars.csv", list(rows[0]), rows)


def maxiter(a):
    runs = _read(a.runs)
    _write(f"{a.out_dir}/maxiter5000_runs.csv", RUN_FIELDS, [{c: r[c] for c in RUN_FIELDS} for r in runs])

    rows = _read(a.paired)
    if a.probe_refits:
        new = {100: _reported_f1(a.probe_refits, "sweep"), 5000: _reported_f1(a.probe_refits, "rerun")}
        for r in rows:
            if r["indicator"] != "probe_macro_f1":
                continue
            key = (f"eps0.01_bs{r['bs']}_d64", r["model"])
            for limit in (100, 5000):
                f1_A, f1, _ = new[limit][key][int(r["seed"])]
                assert f1_A == float(r[f"value_{limit}"]), (key, limit)
                r[f"value_{limit}"] = repr(f1)
            r["diff"] = repr(float(r["value_5000"]) - float(r["value_100"]))
    _write(f"{a.out_dir}/paired_seed_diffs.csv", list(rows[0]), rows)

    groups = {}
    for r in rows:
        groups.setdefault((r["bs"], r["model"], r["indicator"]), []).append(float(r["diff"]))
    _write(f"{a.out_dir}/paired_seed_diffs_summary.csv",
           ["bs", "model", "indicator", "mean_diff", "min_diff", "max_diff", "n_seeds"],
           [dict(bs=b, model=m, indicator=i, mean_diff=repr(float(np.array(d).mean())),
                 min_diff=repr(min(d)), max_diff=repr(max(d)), n_seeds=len(d))
            for (b, m, i), d in groups.items()])


def main():
    global _bwlimit
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bwlimit", type=float, default=0.0, help="Read throttle in MiB/s (0 = off).")
    sub = p.add_subparsers(dest="command", required=True)

    base = "outputs/rq2_downstream/{dataset}/d_out{d_out}"
    s = sub.add_parser("downstream")
    s.add_argument("--parent", default=base)
    s.add_argument("--within", default=base + "/within_split")
    s.add_argument("--lda", default=base + "/lda")
    s.add_argument("--linear", default=base + "/linear")
    s.add_argument("--gaussian", default=base + "/gaussian")
    s.add_argument("--peak", default=base + "/knn")
    s.add_argument("--peak_kernels", default=base + "/knn_kernels")
    s.add_argument("--refit_dirs", default=None, help="Evaluations rerun with a higher probe limit (glob).")

    s = sub.add_parser("probe_refits")
    s.add_argument("--tasks", nargs="+", required=True, help="Directories of per-task A/B fit CSVs.")
    s.add_argument("--extended", nargs="*", default=[], help="Task CSVs rerun with limit 100000.")

    s = sub.add_parser("sweep")
    s.add_argument("--runs", default="outputs/rq3/summaries/run_level.csv")
    s.add_argument("--run_set", default=None, help="Value of the `set` column to keep, if there is one.")
    s.add_argument("--scalars", default="outputs/rq3/summaries/sweep_scalars.csv")
    s.add_argument("--probe_refits", default=None)

    s = sub.add_parser("maxiter")
    s.add_argument("--runs", default="outputs/rq3/maxiter5000/summaries/run_level.csv")
    s.add_argument("--paired", default="outputs/rq3/summaries/paired_seed_diffs.csv")
    s.add_argument("--probe_refits", default=None)

    for s in sub.choices.values():
        s.add_argument("--out_dir", default="outputs/export")
    a = p.parse_args()
    _bwlimit = a.bwlimit
    globals()[a.command](a)


if __name__ == "__main__":
    main()
