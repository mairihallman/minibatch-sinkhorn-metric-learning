#!/usr/bin/env python
"""Compute matched-seed differences (iteration limit 5,000 minus 100) for the six AG
News configurations at eps = 0.01 and d_out = 64 (batch sizes 128 and 512, Word2Vec,
FastText and MPNet, seeds 0-4).

Checks that the single-seed evaluations average back to the five-seed CSVs, then writes
paired_seed_diffs.csv (one row per configuration, indicator and seed) and
paired_seed_diffs_summary.csv (mean, minimum and maximum across seeds) under --out_dir.

The four indicators are test-to-training MAP@R (k = 30,000), probe macro-F1, ARI, and
peak kNN accuracy at k*, the first maximum over k = 1..1,000 of each limit's five-seed
mean curve.
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))

LIMITS = (100, 5000)
BSS = (128, 512)
MODELS = ("word2vec", "fasttext", "mpnet")
SEEDS = (0, 1, 2, 3, 4)
KNN_MAX_K = 1000
MAP_K = 30000       # R = per-class train size
N_TEST = 7600       # ag_news test split

# seed-mean kNN accuracy moves in steps of one document in one seed, 1/(5*7600) ~ 2.6e-5;
# half a step means the per-seed correct counts all match. float32 rounding is ~1e-7
KNN_TOL = 0.5 / (len(SEEDS) * N_TEST)


def _cell(bs):
    return f"eps0.01_bs{bs}_d64"


def _read(path):
    # csvs were written with str() of np.float32/np.float64, i.e. shortest round-trip
    # repr, so a correctly rounded parse gives back the exact value. pandas' default
    # parser isn't guaranteed correctly rounded, round_trip is
    return pd.read_csv(path, float_precision="round_trip")


def _curve(path, n_k):
    df = _read(path)
    assert (df["k"].to_numpy() == np.arange(1, n_k + 1)).all(), f"{path}: expected k = 1..{n_k}"
    # learned_mean was float32; float64 parse then cast recovers it exactly
    return (df["learned_mean"].to_numpy(np.float64).astype(np.float32),
            df["learned_std"].to_numpy(np.float64))


def _summary(path, metric):
    df = _read(path)
    row = df[df["metric"] == metric]
    assert len(row) == 1, f"{path}: {len(row)} rows for {metric}"
    return float(row["learned_mean"].iloc[0]), float(row["learned_std"].iloc[0])


def _per_seed(limit, bs, model, per_seed_dir):
    knn, map_curves, ari, f1 = [], [], [], []
    for s in SEEDS:
        d = os.path.join(per_seed_dir, f"limit{limit}", _cell(bs), f"{model}_seed{s}")
        summary = os.path.join(d, f"summary_metrics_{model}.csv")
        knn_s, knn_sd = _curve(os.path.join(d, f"{model}_knn_curve.csv"), KNN_MAX_K)
        map_s, map_sd = _curve(os.path.join(d, f"{model}_map_curve.csv"), MAP_K)
        ari_s, ari_sd = _summary(summary, "ari")
        f1_s, f1_sd = _summary(summary, "probe_macro_f1")
        # std over one seed is exactly 0; anything else means the dir held more than one L
        assert not knn_sd.any() and not map_sd.any() and ari_sd == 0 and f1_sd == 0, \
            f"{d}: nonzero learned_std, not a single-seed eval"
        knn.append(knn_s)
        map_curves.append(map_s)
        ari.append(ari_s)
        f1.append(f1_s)
    # (S, K) float32 in seed order, same shape/dtype/order as knn_curve_per_seed and
    # map_seed_curves in eval_learned_metric.py, so .mean(axis=0) rounds identically
    return dict(knn=np.stack(knn), map=np.stack(map_curves), ari=ari, probe_macro_f1=f1)


def _five_seed(limit, bs, model, five_seed):
    d = os.path.join(five_seed[limit], _cell(bs))
    summary = os.path.join(d, f"summary_metrics_{model}.csv")
    knn, _ = _curve(os.path.join(d, f"{model}_knn_curve.csv"), KNN_MAX_K)
    map_curve, _ = _curve(os.path.join(d, f"{model}_map_curve.csv"), MAP_K)
    boot = _read(os.path.join(d, f"{model}_knn_best_bootstrap_ci.csv"))
    boot = boot[boot["quantity"] == "learned"]
    assert len(boot) == 1, f"{d}: {len(boot)} learned rows in {model}_knn_best_bootstrap_ci.csv"
    return dict(knn=knn, map_r=map_curve[MAP_K - 1],
                ari=_summary(summary, "ari")[0],
                probe_macro_f1=_summary(summary, "probe_macro_f1")[0],
                boot_k=int(boot["k_learned"].iloc[0]),
                boot_point=float(boot["point_estimate"].iloc[0]),
                boot_n_seeds=int(boot["n_seeds"].iloc[0]))


def _check(limit, bs, model, per, ref):
    """Per-seed values must average back to the five-seed csvs. Returns k*."""
    tag = f"limit {limit} bs {bs} {model}"
    assert ref["boot_n_seeds"] == len(SEEDS), f"{tag}: five-seed eval had {ref['boot_n_seeds']} seeds"

    knn_mean = per["knn"].mean(axis=0)
    dev = np.abs(knn_mean.astype(np.float64) - ref["knn"].astype(np.float64))
    assert dev.max() <= KNN_TOL, (
        f"{tag}: kNN seed-mean curve off by {dev.max() * len(SEEDS) * N_TEST:.2f} "
        f"document-seeds at k={int(dev.argmax()) + 1}")

    # exact: same float32 reduction as the reference, and printing loses nothing
    map_mean = per["map"].mean(axis=0)[MAP_K - 1]
    assert map_mean == ref["map_r"], \
        f"{tag}: MAP@{MAP_K} seed mean {map_mean!r} != five-seed {ref['map_r']!r}"
    for name in ("ari", "probe_macro_f1"):
        m = np.array(per[name]).mean()  # same as learned_vals.mean() on a float64 (S,) array
        assert m == ref[name], f"{tag}: {name} seed mean {m!r} != five-seed {ref[name]!r}"

    k_star = int(np.argmax(knn_mean)) + 1  # first max on ties, like eval_learned_metric.py
    k_ref = int(np.argmax(ref["knn"])) + 1
    assert k_star == k_ref == ref["boot_k"], \
        f"{tag}: k* {k_star} (per-seed mean) vs {k_ref} (knn curve csv) vs {ref['boot_k']} (bootstrap csv)"
    assert float(ref["knn"][k_ref - 1]) == ref["boot_point"], \
        f"{tag}: knn curve at k*={k_ref} {ref['knn'][k_ref - 1]!r} != bootstrap point {ref['boot_point']!r}"
    return k_star


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per_seed_dir", default="outputs/rq3/eval_per_seed")
    parser.add_argument("--eval_100", default="outputs/rq3/sweep/eval")
    parser.add_argument("--eval_5000", default="outputs/rq3/maxiter5000/eval")
    parser.add_argument("--out_dir", default="outputs/rq3/summaries")
    args = parser.parse_args()
    five_seed = {100: args.eval_100, 5000: args.eval_5000}
    rows, summary_rows = [], []
    for bs in BSS:
        for model in MODELS:
            per = {lim: _per_seed(lim, bs, model, args.per_seed_dir) for lim in LIMITS}
            ref = {lim: _five_seed(lim, bs, model, five_seed) for lim in LIMITS}
            k_star = {lim: _check(lim, bs, model, per[lim], ref[lim]) for lim in LIMITS}
            print(f"bs {bs} {model}: reproduces five-seed csvs, k* = {k_star[100]} / {k_star[5000]}")

            # k* chosen once on each limit's 5-seed mean curve, not per seed, so the mean
            # of the 5 diffs equals the diff of the reported peaks
            indicators = {
                "map_at_r": ({lim: per[lim]["map"][:, MAP_K - 1] for lim in LIMITS},
                             {lim: ref[lim]["map_r"] for lim in LIMITS}, np.float32),
                "probe_macro_f1": ({lim: np.array(per[lim]["probe_macro_f1"]) for lim in LIMITS},
                                   {lim: ref[lim]["probe_macro_f1"] for lim in LIMITS}, np.float64),
                "ari": ({lim: np.array(per[lim]["ari"]) for lim in LIMITS},
                        {lim: ref[lim]["ari"] for lim in LIMITS}, np.float64),
                "knn_peak": ({lim: per[lim]["knn"][:, k_star[lim] - 1] for lim in LIMITS},
                             {lim: ref[lim]["knn"][k_star[lim] - 1] for lim in LIMITS}, np.float32),
            }
            for name, (vals, ref_means, ref_dtype) in indicators.items():
                v100 = vals[100].astype(np.float64)
                v5000 = vals[5000].astype(np.float64)
                diff = v5000 - v100
                is_knn = name == "knn_peak"
                for s, a, b, dd in zip(SEEDS, v100, v5000, diff):
                    rows.append(dict(bs=bs, model=model, indicator=name, seed=s,
                                     value_100=a, value_5000=b, diff=dd,
                                     k_star_100=k_star[100] if is_knn else "",
                                     k_star_5000=k_star[5000] if is_knn else ""))

                mean_diff = diff.mean()
                diff_of_means = float(ref_means[5000]) - float(ref_means[100])
                # each reference mean is an n-term recursive sum in ref_dtype then a divide,
                # |err| <= n*u*mean|x|, u = eps/2. two of those plus our own float64 diffs/mean
                # is <= (2n+1)*u*(...); 2*n*eps = 4n*u covers it. ~1e-6 float32, ~1e-15 float64
                tol = KNN_TOL if is_knn else (
                    2 * len(SEEDS) * np.finfo(ref_dtype).eps * (np.abs(v100).mean() + np.abs(v5000).mean()))
                assert abs(mean_diff - diff_of_means) <= tol, (
                    f"bs {bs} {model} {name}: mean of diffs {mean_diff!r} vs diff of "
                    f"five-seed means {diff_of_means!r}, tol {tol:.3g}")
                summary_rows.append(dict(bs=bs, model=model, indicator=name,
                                         mean_diff=mean_diff, min_diff=diff.min(),
                                         max_diff=diff.max(), n_seeds=len(diff),
                                         diff_of_means=diff_of_means))

    os.makedirs(args.out_dir, exist_ok=True)
    out = os.path.join(args.out_dir, "paired_seed_diffs.csv")
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"wrote {out}")
    out = os.path.join(args.out_dir, "paired_seed_diffs_summary.csv")
    pd.DataFrame(summary_rows).to_csv(out, index=False)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
