#!/usr/bin/env python
"""Fit Fisher LDA on the full training split and save L (default: baselines/lda/).

The rows of L are the top (n_classes - 1) generalized eigenvectors of the between-class
and shrunk within-class scatter matrices (S_b, S_w_reg). The output dimension is fixed
at n_classes - 1, and scipy.linalg.eigh normalizes L so L @ S_w_reg @ L.T = I.

BLAS kernel choice and multithreaded reductions can shift float64 results in the last
few bits. Before importing numpy or scipy, this script defaults BLAS to one thread and
the Haswell OpenBLAS kernel.

Usage:
    python src/lda_precompute.py \\
        --dataset ag_news --models word2vec glove
"""

import os

# must precede numpy/scipy import -- DYNAMIC_ARCH openblas otherwise probes the
# CPU to pick a kernel, and multithreaded reduction order isn't bitwise stable
# across thread counts
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_CORETYPE", "Haswell")

import argparse
import hashlib
import json
import random
import subprocess
import time
from datetime import datetime, timezone

import numpy as np
import scipy
import sklearn  # noqa: F401  -- version recorded in metadata only
import threadpoolctl
from scipy.linalg import eigh as geigh

# copied from eval_learned_metric.py to keep this script standalone and torch-free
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
    labels = data["labels"].astype(np.int64)
    return embeddings, labels


def compute_scatter_matrices(pooled, labels, n_classes, chunk_size):
    """Accumulate within- and between-class scatter matrices in float64 chunks in row
    order. Returns (S_w, S_b)."""
    n, d = pooled.shape
    total = np.zeros(d, dtype=np.float64)
    gram = np.zeros((d, d), dtype=np.float64)
    class_total = np.zeros((n_classes, d), dtype=np.float64)
    class_gram = np.zeros((n_classes, d, d), dtype=np.float64)
    class_count = np.zeros(n_classes, dtype=np.int64)
    for start in range(0, n, chunk_size):
        chunk = pooled[start:start + chunk_size].astype(np.float64)
        lab_chunk = labels[start:start + chunk_size]
        total += chunk.sum(axis=0)
        gram += chunk.T @ chunk
        for c in range(n_classes):
            mask = lab_chunk == c
            if not mask.any():
                continue
            xc = chunk[mask]
            class_total[c] += xc.sum(axis=0)
            class_gram[c] += xc.T @ xc
            class_count[c] += mask.sum()
    mu = total / n
    class_means = class_total / class_count[:, None]

    S_t = gram - n * np.outer(mu, mu)
    S_w = np.zeros((d, d), dtype=np.float64)
    for c in range(n_classes):
        S_w += class_gram[c] - class_count[c] * np.outer(class_means[c], class_means[c])
    S_b = S_t - S_w
    # symmetrize away float64 accumulation asymmetry before eigh
    S_w = (S_w + S_w.T) / 2
    S_b = (S_b + S_b.T) / 2
    return S_w, S_b


def fit_lda(S_b, S_w, n_classes, shrinkage):
    """Top (n_classes-1) generalized eigenvectors of (S_b, S_w_reg), largest
    eigenvalue first. Returns (L, eigvals) with L: (n_classes-1, d)."""
    d = S_w.shape[0]
    S_w_reg = (1 - shrinkage) * S_w + shrinkage * (np.trace(S_w) / d) * np.eye(d)
    eigval, eigvec = geigh(S_b, S_w_reg)  # ascending
    top = eigval[-(n_classes - 1):][::-1]
    W = eigvec[:, -(n_classes - 1):][:, ::-1]  # (d, n_classes-1), descending eigenvalue
    return W.T, top  # (n_classes-1, d)


def _canonicalize_signs(L):
    """Flip each row of L so its largest-magnitude entry is positive (first index on
    ties). Eigenvector signs are arbitrary and do not affect distances, so this keeps
    the saved matrix stable across runs."""
    L = L.copy()
    for i in range(L.shape[0]):
        j = np.argmax(np.abs(L[i]))
        if L[i, j] < 0:
            L[i] *= -1
    return L


def _software_versions():
    return {"numpy": np.__version__, "scipy": scipy.__version__, "sklearn": sklearn.__version__}


def _git_info():
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True,
            cwd=os.path.dirname(os.path.abspath(__file__))).stdout.strip()
        dirty = bool(subprocess.run(
            ["git", "status", "--porcelain"], capture_output=True, text=True, check=True,
            cwd=os.path.dirname(os.path.abspath(__file__))).stdout.strip())
        return {"git_commit": commit, "git_dirty": dirty}
    except Exception:
        return {"git_commit": None, "git_dirty": None}


def main():
    run_start = time.perf_counter()
    parser = argparse.ArgumentParser(description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True,
        help="Dataset subdir under embeddings/ (e.g. ag_news).")
    parser.add_argument("--models", nargs="+", default=list(MODEL_REGISTRY),
        choices=list(MODEL_REGISTRY),
        help=f"Which embedding models to fit LDA on. Default: all of {list(MODEL_REGISTRY)}.")
    parser.add_argument("--shrinkage", type=float, default=1e-3,
        help="Ridge shrinkage toward (trace(S_w)/d)*I before the generalized "
             "eigendecomposition (S_w isn't guaranteed well-conditioned in "
             "high-dim/low-N-per-class regimes).")
    parser.add_argument("--chunk_size", type=int, default=20000,
        help="Rows per chunk for the float64 scatter-matrix accumulation.")
    parser.add_argument("--out_dir", default="baselines/lda",
        help="Output directory for cached L matrices + metadata.")
    args = parser.parse_args()

    random.seed(0)
    np.random.seed(0)

    os.makedirs(args.out_dir, exist_ok=True)

    with threadpoolctl.threadpool_limits(1):
        for model in args.models:
            print(f"\n{'=' * 72}\n  MODEL  {model}\n{'=' * 72}")
            print(f"Loading {args.dataset}/{model} train split (full, no subsampling)...")
            X, y = load_embeddings(args.dataset, model)
            n_classes = int(y.max()) + 1
            d_in = X.shape[1]
            d_out = n_classes - 1
            print(f"  {X.shape[0]} examples, d_in={d_in}, n_classes={n_classes}, "
                  f"d_out={d_out}")

            _hasher = hashlib.sha256()
            _hasher.update(np.ascontiguousarray(X).data)
            _hasher.update(np.ascontiguousarray(y).data)
            data_hash = _hasher.hexdigest()

            t0 = time.time()
            S_w, S_b = compute_scatter_matrices(X, y, n_classes, args.chunk_size)
            print(f"  Scatter matrices computed ({time.time() - t0:.1f}s)")

            t0 = time.time()
            L, eigvals = fit_lda(S_b, S_w, n_classes, args.shrinkage)
            L = _canonicalize_signs(L)
            L = np.asarray(L, dtype=np.float32)
            print(f"  Fit complete ({time.time() - t0:.1f}s). "
                  f"top eigenvalues: {np.array2string(eigvals, precision=4)}")

            out_path = os.path.join(args.out_dir, f"lda_{args.dataset}_{model}_rank{d_out}.npy")
            meta_path = out_path[:-len(".npy")] + ".meta.json"

            out_hasher = hashlib.sha256()
            out_hasher.update(np.ascontiguousarray(L).data)

            meta = {
                "dataset": args.dataset, "embedding_model": model,
                "n_classes": n_classes, "d_in": d_in, "d_out": d_out,
                "shrinkage": args.shrinkage, "chunk_size": args.chunk_size,
                "seed": 0,
                "eigenvalues": eigvals.tolist(),
                "L_shape": list(L.shape),
                "data_hash": data_hash,
                "output_hash": out_hasher.hexdigest(),
                "software_versions": _software_versions(),
                "env": {
                    "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
                    "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
                    "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
                    "OPENBLAS_CORETYPE": os.environ.get("OPENBLAS_CORETYPE"),
                },
                **_git_info(),
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }

            # array before metadata, both atomic (tmp + os.replace), same as
            # lmnn_gpu_precompute.py -- metadata never describes a partial file
            npy_tmp = out_path + ".tmp"
            with open(npy_tmp, "wb") as f:
                np.save(f, L)
            os.replace(npy_tmp, out_path)
            meta_tmp = meta_path + ".tmp"
            with open(meta_tmp, "w") as f:
                json.dump(meta, f, indent=2)
            os.replace(meta_tmp, meta_path)
            print(f"  Saved LDA L {L.shape} -> {out_path}  (metadata -> {meta_path})")

    elapsed = time.perf_counter() - run_start
    hours, remainder = divmod(elapsed, 3600)
    minutes, seconds = divmod(remainder, 60)
    print(f"\nTotal wall-clock time: {int(hours):02d}:{int(minutes):02d}:{seconds:05.2f}")


if __name__ == "__main__":
    main()
