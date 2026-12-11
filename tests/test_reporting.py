"""Tests for persisted regression tables and coefficient plots."""

from pathlib import Path
import tempfile
import unittest

import pandas as pd

from earnings_call_analysis.reporting import save_regression_reports


class RegressionReportingTests(unittest.TestCase):
    def test_saves_combined_table_and_one_plot_per_outcome(self) -> None:
        estimates = pd.DataFrame(
            [
                {
                    "outcome": outcome,
                    "x": "lm_full_call_tone_z",
                    "n": 80,
                    "coef": 0.1,
                    "std_err": 0.04,
                    "ci_low": 0.02,
                    "ci_high": 0.18,
                    "t": 2.5,
                    "p": 0.01,
                    "r2": 0.2,
                    "adj_r2": 0.15,
                }
                for outcome in ("CAR01-ff3", "CAR-11-ff3")
            ]
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            outputs = save_regression_reports(
                {"Dictionary": estimates, "Comparison": estimates.iloc[:1]},
                temp_dir,
            )

            table_path = Path(outputs["table"])
            saved = pd.read_csv(table_path)
            plot_paths = [Path(path) for path in outputs["plots"]]

            self.assertTrue(table_path.is_file())
            self.assertEqual(len(saved), 3)
            self.assertIn("ci_low", saved.columns)
            self.assertIn("ci_high", saved.columns)
            self.assertEqual(len(plot_paths), 2)
            self.assertTrue(all(path.is_file() for path in plot_paths))


if __name__ == "__main__":
    unittest.main()
