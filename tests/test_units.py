"""Checks Sinkhorn divergence, LMNN loss, NMI/ARI, truncation and included tables."""
import csv
import os
import sys
import unittest

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np

from common import ROOT, SRC

sys.path.insert(0, SRC)


def rows(*path):
    with open(os.path.join(ROOT, *path), newline="") as f:
        return list(csv.DictReader(f))


class TestUnits(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # imported here bc jax would otherwise sit in memory while test_pipeline runs its subprocesses
        global jnp, ml, bw, ev
        import jax.numpy as jnp
        import metric_learning as ml
        import blockwise as bw
        import eval_learned_metric as ev

    def setUp(self):
        self.rng = np.random.default_rng(0)

    def test_debiased_divergence_is_zero_on_identical_batches(self):
        x = jnp.asarray(self.rng.normal(size=(16, 4)), dtype=jnp.float32)
        same = ml._sinkhorn_div_single(x, x, 0.5, 200)[0]
        shifted = ml._sinkhorn_div_single(x, x + 1.0, 0.5, 200)[0]
        self.assertAlmostEqual(float(same), 0.0, places=4)
        self.assertGreater(float(shifted), 1.0)

    def test_lmnn_loss_does_not_depend_on_block_size(self):
        X = self.rng.normal(size=(30, 5)).astype(np.float32)
        y = np.repeat(np.arange(3), 10)
        targets = bw.target_neighbors(X, y, 3)
        pull = bw.target_pull_matrix(X, targets)
        L = jnp.asarray(self.rng.normal(size=(2, 5)), dtype=jnp.float32)
        losses = [float(bw.lmnn_loss(L, jnp.asarray(X), jnp.asarray(y), targets, pull, mu=0.5, block_size=b))
                  for b in (7, 30)]
        self.assertAlmostEqual(losses[0] / losses[1], 1.0, places=5)

    def test_contingency_statistics_match_sklearn(self):
        from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
        y, c = self.rng.integers(0, 4, 200), self.rng.integers(0, 4, 200)
        C = np.zeros((1, 4, 4))
        np.add.at(C[0], (y, c), 1)
        self.assertAlmostEqual(float(np.ravel(ev._nmi_from_contingency(C))[0]), normalized_mutual_info_score(y, c), places=12)
        self.assertAlmostEqual(float(np.ravel(ev._ari_from_contingency(C))[0]), adjusted_rand_score(y, c), places=12)

    def test_truncation_prefers_trailing_then_leading_junk(self):
        import generate_embeddings as g

        def words(text, **_):
            return {"input_ids": text.split() if isinstance(text, str) else [t.split() for t in text]}
        out, steps = g.truncate_sentences(
            ["short one", "cats chase dogs the of", "the of cats chase dogs", "cats chase dogs near Paris"], 3, words)
        self.assertEqual(out, ["short one", "cats chase dogs", "cats chase dogs", "cats chase dogs"])
        self.assertEqual(steps, {1: 1, 2: 1, 3: 1})

    def test_hyperparameter_table_is_complete(self):
        table = rows("experiments", "rq1_rq2_shared", "hyperparameters.csv")
        keys = {(r["objective"], r["dataset"], r["d_out"], r["model"]) for r in table}
        self.assertEqual((len(table), len(keys)), (90, 90))

    def test_result_tables_are_complete(self):
        sweep = rows("results", "rq3_sensitivity", "sweep_scalars.csv")
        self.assertEqual(len({(r["cell"], r["model"]) for r in sweep}), 780)
        self.assertEqual(sum(int(r["n_probe_refits"]) for r in sweep), 842)
        self.assertEqual(len(rows("results", "rq3_sensitivity", "sweep_runs.csv")), 3900)
        absolute = rows("results", "rq2_downstream", "absolute_performance.csv")
        self.assertEqual(len({(r["dataset"], r["d_out"], r["model"]) for r in absolute}), 30)
        self.assertEqual(len(rows("results", "rq1_geometry", "pr_by_method.csv")), 490)


if __name__ == "__main__":
    unittest.main()
