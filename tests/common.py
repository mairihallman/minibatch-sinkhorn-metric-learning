"""Helpers for synthetic embeddings and running repo scripts in subprocesses."""
import os
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")
EXPERIMENTS = os.path.join(ROOT, "experiments")


def make_embeddings(root, n_train=80, n_test=30, n_classes=4, d=300):
    rng = np.random.default_rng(0)
    means = 0.3 * rng.normal(size=(n_classes, d))
    out = os.path.join(root, "embeddings", "ag_news", "word2vec")
    os.makedirs(out)
    for split, n in (("train", n_train), ("test", n_test)):
        labels = rng.permutation(np.repeat(np.arange(n_classes), n)).astype(np.int32)
        X = means[labels] + rng.normal(size=(len(labels), d)) * np.linspace(1.5, 0.1, d)
        X = (X / np.linalg.norm(X, axis=1, keepdims=True)).astype(np.float32)
        np.savez(os.path.join(out, f"{split}.npz"), pooled=X, labels=labels)


def run(cwd, script, *args):
    """Run a repo script on CPU in cwd so nothing is written to the checkout."""
    env = dict(os.environ, JAX_PLATFORMS="cpu", CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1",
               JAX_COMPILATION_CACHE_DIR=os.path.join(cwd, ".jax_cache"))
    p = subprocess.run([sys.executable, os.path.join(ROOT, script), *map(str, args)],
                       cwd=cwd, env=env, capture_output=True, text=True)
    if p.returncode:
        raise AssertionError(f"{script} failed\n{p.stdout[-1500:]}\n{p.stderr[-1500:]}")
    return p.stdout
