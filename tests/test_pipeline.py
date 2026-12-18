"""Tests training with each objective, baselines, evaluations, EWMA sweep and
participation ratios on synthetic data."""

import csv
import os
import tempfile
import unittest

import numpy as np
from common import make_embeddings, run

DATA = ("--dataset", "ag_news", "--n_classes", 4, "--models", "word2vec")
SMALL = (
    "--d_out",
    8,
    "--batch_size",
    16,
    "--n_passes",
    2,
    "--n_seeds",
    2,
    "--eval_frac",
    0.25,
    "--lr",
    0.005,
    "--reg_lambda",
    0.002,
    "--val_k",
    10,
    "--precision_at_k",
    10,
)
BOOT = ("--bootstrap", "--n_bootstrap", 20, "--bootstrap_backend", "cpu")


def read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


class TestPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = cls.tmp.name
        make_embeddings(cls.dir)
        for objective in ("sinkhorn", "mean", "mmd"):
            cls.train(objective, cls.out(objective))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    @staticmethod
    def out(objective):
        return f"outputs/rq1_rq2/{objective}/ag_news/d_out8"

    @classmethod
    def train(cls, objective, out):
        script = "run_mmd.py" if objective == "mmd" else "run.py"
        pre = () if objective == "mmd" else ("--objective", objective)
        run(
            cls.dir,
            f"experiments/rq1_rq2_shared/{script}",
            *pre,
            "--ot_diag_dir",
            f"{out}/ot_diag",
            "--",
            *DATA,
            *SMALL,
            "--epsilon",
            1.0,
            "--save_L_dir",
            f"{out}/saved_metrics",
            "--save_run_data_dir",
            f"{out}/run_data",
        )

    def L(self, out, seed=0):
        return np.load(
            os.path.join(self.dir, out, "saved_metrics", f"word2vec_seed{seed}.npy")
        )

    def test_objectives_give_different_metrics(self):
        Ls = {o: self.L(self.out(o)) for o in ("sinkhorn", "mean", "mmd")}
        for L in Ls.values():
            self.assertEqual((L.shape, L.dtype), ((8, 300), np.float32))
            self.assertTrue(np.isfinite(L).all())
        self.assertFalse(np.array_equal(Ls["sinkhorn"], Ls["mean"]))
        self.assertFalse(np.array_equal(Ls["sinkhorn"], Ls["mmd"]))

    def test_training_is_deterministic(self):
        self.train("sinkhorn", "again")
        for seed in (0, 1):
            np.testing.assert_array_equal(
                self.L(self.out("sinkhorn"), seed), self.L("again", seed)
            )

    def test_baselines_and_evaluations(self):
        run(
            self.dir,
            "src/lda_precompute.py",
            "--dataset",
            "ag_news",
            "--models",
            "word2vec",
        )
        # few iterations and a loose ftol, only needs to count as converged
        run(
            self.dir,
            "src/lmnn_gpu_precompute.py",
            "--dataset",
            "ag_news",
            "--embedding_model",
            "word2vec",
            "--rank",
            8,
            "--block_size",
            64,
            "--max_iter",
            25,
            "--ftol",
            0.5,
        )
        ot, lin, rbf = (
            self.out(o) + "/saved_metrics" for o in ("sinkhorn", "mean", "mmd")
        )
        rq2, knn = "experiments/rq2_downstream/", ("--knn_max_k", 50)
        lmnn = ("--eval_LMNN", "--lmnn_rank", 8)

        run(
            self.dir,
            "src/eval_learned_metric.py",
            *DATA,
            *knn,
            *lmnn,
            "--eval_LDA",
            *BOOT,
            "--metrics_dir",
            ot,
            "--out_dir",
            "ev",
        )
        run(
            self.dir,
            rq2 + "eval_learned_metric_within_split.py",
            *DATA,
            *lmnn,
            *BOOT,
            "--metrics_dir",
            ot,
            "--out_dir",
            "ev/within_split",
        )
        run(
            self.dir,
            rq2 + "eval_learned_metric_lda.py",
            *DATA,
            *knn,
            *BOOT,
            "--metrics_dir",
            ot,
            "--out_dir",
            "ev/lda",
        )
        run(
            self.dir,
            rq2 + "eval_mean_vs_ot.py",
            *DATA,
            *knn,
            *BOOT,
            "--metrics_dir",
            lin,
            "--ot_metrics_dir",
            ot,
            "--out_dir",
            "ev/linear",
        )
        run(
            self.dir,
            rq2 + "eval_mmd.py",
            *DATA,
            *knn,
            *BOOT,
            "--metrics_dir",
            rbf,
            "--sinkhorn_metrics_dir",
            ot,
            "--centroid_metrics_dir",
            lin,
            "--out_dir",
            "ev/gaussian",
        )

        def rows(folder):
            return {
                (r["metric"], r["k"], r["quantity"]): r
                for r in read(
                    os.path.join(self.dir, folder, "word2vec_bootstrap_ci.csv")
                )
            }

        main, within, lda, linear = (
            rows("ev"),
            rows("ev/within_split"),
            rows("ev/lda"),
            rows("ev/linear"),
        )
        # the query never counts as its own neighbour, 30 test docs per class
        self.assertIn(("map_within_split", "29", "learned"), within)
        self.assertNotIn(("map_within_split", "30", "learned"), within)
        for key, r in main.items():
            self.assertLessEqual(float(r["ci_lower"]), float(r["ci_upper"]), key)
        # same quantity from two scripts
        for metric in ("ari", "probe_macro_f1"):
            key = (metric, "", "delta_lda")
            self.assertAlmostEqual(
                float(main[key]["point_estimate"]),
                float(lda[key]["point_estimate"]),
                places=12,
            )
        # delta_ot = linear - ot
        ari = ("ari", "", "learned")
        self.assertAlmostEqual(
            float(linear["ari", "", "delta_ot"]["point_estimate"]),
            float(linear[ari]["point_estimate"]) - float(main[ari]["point_estimate"]),
            places=12,
        )

    def test_sweep_selects_by_ewma_and_stops_early(self):
        # 3 updates per pass and a checkpoint every 800, so one checkpoint and then a tail
        args = (
            "--",
            "--models",
            "word2vec",
            "--d_out",
            3,
            "--batch_size",
            16,
            "--n_passes",
            300,
            "--n_seeds",
            1,
            "--eval_frac",
            0.4,
            "--epsilon",
            5,
            "--max_iter",
            20,
            "--precision_at_k",
            10,
        )
        run(
            self.dir,
            "experiments/rq3_sensitivity/run.py",
            *args,
            "--save_L_dir",
            "full/saved_metrics",
            "--save_run_data_dir",
            "full/run_data",
        )
        run(
            self.dir,
            "experiments/rq3_sensitivity/run_maxiter.py",
            *args,
            "--save_L_dir",
            "cut/saved_metrics",
            "--save_run_data_dir",
            "cut/run_data",
        )
        full, cut = (
            np.load(
                os.path.join(self.dir, d, "run_data", "word2vec_seed0.npz"),
                allow_pickle=True,
            )
            for d in ("full", "cut")
        )
        self.assertEqual(int(full["log_every"]), 800)
        self.assertTrue(np.isposinf(full["val_loss"][0]))  # update 0 can't be selected
        self.assertEqual(int(cut["n_updates_applied"]), 800)
        self.assertGreater(int(full["n_updates_applied"]), 800)
        np.testing.assert_array_equal(self.L("full"), self.L("cut"))

    def test_participation_ratio(self):
        # five equal singular values -> participation ratio 5
        folder = os.path.join(
            self.dir, "outputs/rq1_rq2/sinkhorn/ag_news/d_out64/saved_metrics"
        )
        os.makedirs(folder)
        np.save(
            os.path.join(folder, "word2vec_seed0.npy"),
            2 * np.eye(64, 300, dtype=np.float32) * (np.arange(300) < 5),
        )
        run(self.dir, "experiments/rq1_geometry/spectra.py")
        out = [
            r
            for r in read(
                os.path.join(self.dir, "outputs/rq1_geometry/pr_by_method.csv")
            )
            if r["method"] == "OT"
        ]
        self.assertEqual([float(r["pr"]) for r in out], [5.0])


if __name__ == "__main__":
    unittest.main()
