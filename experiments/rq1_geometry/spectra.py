#!/usr/bin/env python3
"""Participation ratios of M = L^T L for the learned metrics and baselines in RQ1.

Writes outputs/rq1_geometry/pr_by_method.csv. Missing files are skipped and listed at
the end.
"""
import os
os.environ.update({"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
from pathlib import Path
import re
import sys
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))
OUT = Path("outputs/rq1_geometry")
MODELS = ["word2vec", "glove", "fasttext", "mpnet", "bge"]
DATA = {"ag": "ag_news", "db": "dbpedia_14"}
RANKS = [0, 64, 128]

rows, warnings = [], []

def metrics(s):
    s = np.asarray(s, dtype=np.float64)
    q = s*s; qsum=q.sum()
    return dict(pr=qsum*qsum/(q*q).sum())

def put(method, dataset, model, rank_arg, seed, s):
    d = dict(dataset=dataset, n_classes=4 if dataset=="ag_news" else 14,
             model=model, method=method, d_out="d_in" if rank_arg==0 else rank_arg, seed=seed)
    d.update(metrics(s)); rows.append(d)

def load_saved(method, base):
    # each saved array is exactly the transform used in downstream eval
    for ds, dsname in DATA.items():
        for rank in RANKS:
            folder = base.format(ds=dsname, rank=rank)
            p = Path(folder) / "saved_metrics"
            if not p.exists():
                warnings.append(f"missing directory: {p}"); continue
            for f in sorted(p.glob("*_seed*.npy")):
                m=re.match(r"(.+)_seed(\d+)\.npy$",f.name)
                if not m: continue
                model, seed=m.group(1), int(m.group(2))
                L=np.asarray(np.load(f), dtype=np.float64)
                put(method, dsname, model, rank, seed, np.linalg.svd(L,compute_uv=False))

OT="outputs/rq1_rq2/sinkhorn/{ds}/d_out{rank}"
MEAN="outputs/rq1_rq2/mean/{ds}/d_out{rank}"
MMD="outputs/rq1_rq2/mmd/{ds}/d_out{rank}"
load_saved("OT",OT); load_saved("Linear",MEAN); load_saved("Gaussian",MMD)

for ds, dsname in DATA.items():
  for model in MODELS:
    for rank in RANKS:
      p=Path("baselines")/"lmnn"/f"lmnn_{dsname}_{model}_rank{rank}.npy"
      if p.exists():
        L=np.asarray(np.load(p),dtype=np.float64); put("LMNN",dsname,model,rank,"",np.linalg.svd(L,compute_uv=False))
      else: warnings.append(f"missing LMNN {p}")
    lr=3 if ds=="ag" else 13
    p=Path("baselines")/"lda"/f"lda_{dsname}_{model}_rank{lr}.npy"
    if p.exists():
      L=np.asarray(np.load(p),dtype=np.float64); put("LDA",dsname,model,"","",np.linalg.svd(L,compute_uv=False))
    else: warnings.append(f"missing LDA {p}")

rows.sort(key=lambda r: (r["dataset"], MODELS.index(r["model"]),
                         [64, 128, "d_in", ""].index(r["d_out"]),
                         ["OT", "Linear", "Gaussian", "LMNN", "LDA"].index(r["method"]), r["seed"]))
OUT.mkdir(parents=True, exist_ok=True)
df=pd.DataFrame(rows)
df.to_csv(OUT/"pr_by_method.csv",index=False)
for warning in warnings:
    print(warning)
print(f"wrote {len(df)} rows to {OUT/'pr_by_method.csv'}")
