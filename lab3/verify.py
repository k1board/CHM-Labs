import statistics
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from analysis import (
    FEATURES, SEED, SPECIES, bootstrap, empirical_cdf, iris_frame, petal_summary,
    petals_by_species, stability, strongest_pair, summary, synthetic_samples,
)


ROOT = Path(__file__).resolve().parent


class DataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.samples = synthetic_samples()
        cls.iris = iris_frame()
        cls.groups = petals_by_species(cls.iris)

    def test_generation(self):
        self.assertEqual(self.samples.shape, (1000, 3))
        pd.testing.assert_frame_equal(self.samples, synthetic_samples())
        self.assertTrue(self.samples["B"].between(-3, 3).all())
        self.assertEqual((self.samples["C"] < 0).sum(), 500)
        self.assertTrue((self.samples["C"][:500] > 0).any())
        np.testing.assert_allclose(self.samples.mean(), [-0.00033828, -0.05474896, -0.01929870], atol=1e-8)

    def test_iris(self):
        self.assertEqual(self.iris.shape, (150, 5))
        self.assertEqual(self.iris.columns.tolist(), FEATURES + ["species"])
        self.assertFalse(self.iris.isna().any().any())
        self.assertEqual(list(self.iris["species"].cat.categories), SPECIES)
        self.assertEqual([len(g) for g in self.groups.values()], [50] * 3)

    def test_statistics(self):
        stats = summary(self.samples, self.iris)
        for key, series in [*self.samples.items(), *self.iris[FEATURES].items()]:
            row = stats.loc[key]
            q1, median, q3 = statistics.quantiles(series, method="inclusive")
            self.assertAlmostEqual(row["mean"], statistics.mean(series))
            self.assertAlmostEqual(row["sd"], statistics.pstdev(series))
            self.assertAlmostEqual(row["sd_corrected"], statistics.stdev(series))
            self.assertAlmostEqual(row["median"], median)
            self.assertAlmostEqual(row["iqr"], q3 - q1)
            self.assertAlmostEqual(row["range"], max(series) - min(series))
        self.assertEqual(stats.loc[self.samples.columns, "sd"].idxmax(), "C")
        self.assertEqual(stats.loc[FEATURES, "iqr"].idxmax(), "petal_length")

    def test_petals(self):
        info = petal_summary(self.groups)
        np.testing.assert_allclose(info["mean"], [1.462, 4.26, 5.552])
        np.testing.assert_allclose(info["median"], [1.5, 4.35, 5.55])
        np.testing.assert_allclose(info["iqr"], [0.175, 0.6, 0.775])
        np.testing.assert_array_equal(info["outliers"], [4, 1, 0])
        np.testing.assert_array_equal(info["eq_4"], [0, 5, 0])
        np.testing.assert_array_equal(info["le_4"], [50, 16, 0])
        np.testing.assert_allclose(info["share_le_4"], [1, 0.32, 0])

    def test_cdf(self):
        for x in [*self.samples.to_numpy().T, *self.groups.values(), [1, 2, 2, 4]]:
            points, shares = empirical_cdf(x)
            self.assertTrue((np.diff(points) > 0).all())
            self.assertTrue((np.diff(shares) > 0).all())
            self.assertEqual(shares[-1], 1)
            for t in [0, 1.5, 2, 4, np.median(x), max(x) + 1]:
                k = np.searchsorted(points, t, side="right")
                self.assertAlmostEqual(shares[k - 1] if k else 0, np.mean(np.array(x) <= t))

    def test_correlation(self):
        corr = self.iris[FEATURES].corr()
        np.testing.assert_allclose(corr, np.corrcoef(self.iris[FEATURES].to_numpy().T))
        first, second, r = strongest_pair(corr)
        self.assertEqual((first, second), ("petal_length", "petal_width"))
        self.assertAlmostEqual(r, 0.962865431402796)
        example = pd.DataFrame([[1, 0.4, -0.9], [0.4, 1, -0.3], [-0.9, -0.3, 1]])
        self.assertEqual(strongest_pair(example), (0, 2, -0.9))

    def test_bootstrap(self):
        x = self.groups["setosa"].to_numpy()
        results = bootstrap(x)
        self.assertEqual(results.shape, (1000, 2))
        rng = np.random.default_rng(SEED)
        for mean, median in results.itertuples(index=False, name=None):
            sample = x[rng.integers(0, len(x), size=len(x))]
            self.assertAlmostEqual(mean, statistics.mean(sample))
            self.assertAlmostEqual(median, statistics.median(sample))
        stats = stability(x, results)
        np.testing.assert_allclose(stats["original"], [1.462, 1.5])
        np.testing.assert_allclose(stats["sd"], [0.0242075022, 0.0458452833])
        np.testing.assert_allclose(stats["mean_abs_change"], [0.01929, 0.03890])

    def test_saved_files(self):
        for name, frame in [("samples", self.samples), ("iris", self.iris)]:
            df = pd.read_csv(ROOT / "data" / f"{name}.csv")
            numeric = frame.select_dtypes("number").columns
            np.testing.assert_allclose(df[numeric], frame[numeric], atol=1e-14)
            if name == "iris":
                np.testing.assert_array_equal(df["species"], frame["species"])
        saved = pd.read_csv(ROOT / "results" / "bootstrap.csv", index_col=0)
        pd.testing.assert_frame_equal(saved, bootstrap(self.groups["setosa"]))
        ordered = pd.read_csv(ROOT / "results" / "sorted_A.csv")["A"]
        np.testing.assert_allclose(ordered, np.sort(self.samples["A"]))
        for n in range(1, 10):
            png = next((ROOT / "plots").glob(f"{n:02}_*.png"))
            self.assertEqual(png.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
        for n in [2, 5, 6]:
            html = next((ROOT / "plots").glob(f"{n:02}_*.html")).read_text(encoding="utf-8")
            self.assertIn("Plotly.newPlot", html)
            self.assertIn("plotly.js v", html)
            self.assertNotIn('<script src="https://', html)


if __name__ == "__main__":
    unittest.main(verbosity=2)
