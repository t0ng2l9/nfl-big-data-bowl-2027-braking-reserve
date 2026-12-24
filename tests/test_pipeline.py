"""Stdlib unittest suite:  python3 -m unittest discover -s tests -v"""
import sys, tempfile, unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.data_loader import load_tracking, validate
from src.features import player_features, rep_features
from src.stats_model import bh_fdr, cv_r2, partial_corr
from src.synthetic import generate


class TestFeatures(unittest.TestCase):
    def test_constant_speed_straight_line(self):
        t = np.arange(0, 3, 0.1)
        f = rep_features(8.0 * t, np.zeros_like(t))
        self.assertAlmostEqual(f["peak_speed"], 8.0, delta=0.3)
        self.assertAlmostEqual(f["distance"], 8.0 * 2.9, delta=1.0)

    def test_cod_retention_bounds(self):
        tracking, _ = generate(12, seed=1)
        feats, reps = player_features(tracking)
        vals = reps["cod_retention"].dropna()
        self.assertTrue(((vals >= 0) & (vals <= 1.5)).all())
        self.assertEqual(len(feats), 12)

    def test_decay_is_negative_on_average(self):
        # Generator plants decay; feature must recover its sign.
        tracking, _ = generate(60, seed=2)
        feats, _ = player_features(tracking)
        self.assertLess(feats["explosiveness_decay"].mean(), 0)


class TestSyntheticAndStats(unittest.TestCase):
    def test_reproducible_and_labelled(self):
        a, pa = generate(10, seed=7)
        b, _ = generate(10, seed=7)
        pd.testing.assert_frame_equal(a, b)
        self.assertTrue((a["source"] == "SYNTHETIC").all())
        self.assertTrue((pa["source"] == "SYNTHETIC").all())

    def test_partial_corr_removes_confounder(self):
        rng = np.random.default_rng(0)
        c = rng.normal(size=500)
        x, y = c + rng.normal(0, 0.3, 500), c + rng.normal(0, 0.3, 500)
        r_raw = np.corrcoef(x, y)[0, 1]
        r_part, _ = partial_corr(x, y, c)
        self.assertGreater(r_raw, 0.8)
        self.assertLess(abs(r_part), 0.15)

    def test_cv_r2_recovers_signal_and_bh(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(200, 3))
        y = X @ [1.0, -2.0, 0.0] + rng.normal(0, 0.5, 200)
        self.assertGreater(cv_r2(X, y)[0], 0.8)
        q = bh_fdr([0.001, 0.04, 0.5])
        self.assertTrue(np.all((q >= 0) & (q <= 1)) and q[0] < q[2])


class TestLoader(unittest.TestCase):
    def test_alias_mapping_and_validation(self):
        raw = pd.DataFrame({"nflId": [1] * 20, "playId": [9] * 20,
                            "frameId": range(1, 21),
                            "x": np.linspace(0, 15, 20), "y": np.zeros(20)})
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "tracking.csv"
            raw.to_csv(p, index=False)
            df = load_tracking(p)
        self.assertAlmostEqual(df["t"].max(), 1.9, places=6)  # frame->seconds
        rep = validate(df)
        self.assertAlmostEqual(rep["dt_median_s"], 0.1, places=6)
        self.assertIn("units_warning", rep)

    def test_unknown_schema_fails_loudly(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "bad.csv"
            pd.DataFrame({"foo": [1]}).to_csv(p, index=False)
            with self.assertRaises(ValueError):
                load_tracking(p)


if __name__ == "__main__":
    unittest.main()
