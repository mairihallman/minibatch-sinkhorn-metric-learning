"""Write the AG News sweep scalar indicators to --out, one row per configuration (eps,
batch size, d_out and model).

Reads the CSVs from src/eval_learned_metric.py under --eval_dir. Uses the evaluator's
seed means and population standard deviations (ddof=0) for ARI, probe macro-F1,
test-to-training MAP@R (k = 30,000) and peak kNN accuracy. Peak kNN uses the first
maximum of the seed-mean curve and the SD at that k. Also copies baseline MAP@R and ARI.
"""

import argparse
import csv
import os
import re
import sys
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))

MODELS = ["word2vec", "glove", "fasttext", "mpnet", "bge"]
HEADER = ["k", "full_rank", "pca", "lmnn", "lda", "learned_mean", "learned_std"]
R_TRAIN = "30000"  # ag_news train is balanced, 30000/class


def last_row(path):
    with open(path) as f:  # only need the last of 30000 rows
        head = f.readline().strip().split(",")
        f.seek(0, 2)
        f.seek(max(f.tell() - 4096, 0))
        last = f.read().strip().splitlines()[-1].split(",")
    assert head == HEADER, f"{path}: unexpected header {head}"
    assert len(last) == len(HEADER), f"{path}: ragged last row"
    assert last[0] == R_TRAIN, f"{path}: map_curve doesn't end at k = R"
    return last


def load(eval_dir):
    rows = []
    for d in sorted(eval_dir.iterdir()):
        g = re.fullmatch(r"eps([0-9.e+-]+)_bs(\d+)_d(\d+)", d.name)
        if not g:
            continue
        cfg = dict(
            cell=d.name,
            eps=float(g.group(1)),
            batch_size=int(g.group(2)),
            d_out=int(g.group(3)),
        )
        for model in MODELS:
            summary = d / f"summary_metrics_{model}.csv"
            if not summary.exists():
                continue
            with open(d / f"{model}_knn_best_bootstrap_ci.csv") as f:
                n = int(
                    next(
                        b["n_seeds"]
                        for b in csv.DictReader(f)
                        if b["quantity"] == "learned"
                    )
                )
            with open(summary) as f:
                s = {r["metric"]: r for r in csv.DictReader(f)}
            with open(d / f"{model}_knn_curve.csv") as f:
                peak = max(csv.DictReader(f), key=lambda r: float(r["learned_mean"]))
            last = dict(zip(HEADER, last_row(d / f"{model}_map_curve.csv")))
            row = dict(
                cfg,
                model=model,
                n_seeds=n,
                ari=float(s["ari"]["learned_mean"]),
                ari_sd=float(s["ari"]["learned_std"]),
                probe_macro_f1=float(s["probe_macro_f1"]["learned_mean"]),
                probe_macro_f1_sd=float(s["probe_macro_f1"]["learned_std"]),
                knn_peak=float(peak["learned_mean"]),
                knn_peak_sd=float(peak["learned_std"]),
                k_star=int(peak["k"]),
                map_r=float(last["learned_mean"]),
                map_r_sd=float(last["learned_std"]),
            )
            for key, src in [("map_r", last), ("ari", s["ari"])]:
                for baseline in ("full_rank", "pca", "lmnn", "lda"):
                    row[f"{key}_{baseline}"] = (
                        float(src[baseline]) if src[baseline] else ""
                    )
            rows.append(row)
    rows.sort(
        key=lambda r: (r["eps"], r["batch_size"], r["d_out"], MODELS.index(r["model"]))
    )
    assert len(
        {(r["eps"], r["batch_size"], r["d_out"], r["model"]) for r in rows}
    ) == len(rows)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval_dir", type=Path, default="outputs/rq3/sweep/eval")
    parser.add_argument(
        "--out", type=Path, default="outputs/rq3/summaries/sweep_scalars.csv"
    )
    args = parser.parse_args()
    rows = load(args.eval_dir)
    if not rows:
        parser.error(f"no sweep evaluations found in {args.eval_dir}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(rows[0].keys())
        for row in rows:
            w.writerow(repr(v) if isinstance(v, float) else v for v in row.values())
    print(f"wrote {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
