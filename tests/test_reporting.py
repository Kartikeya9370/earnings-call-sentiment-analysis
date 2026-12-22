"""Tests for persisted regression tables and coefficient plots."""

import tempfile
import unittest
from pathlib import Path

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

    def test_labels_predictors_by_family_and_section(self) -> None:
        estimates = pd.DataFrame(
            {
                "outcome": "CAR01-ff3",
                "x": [
                    "harvard_full_call_tone_z",
                    "lm_negation_presentation_tone_z",
                    "custom_qa_answers_tone_z",
                    "full_call_finbert_tone_z",
                ],
                "coef": [0.1, 0.2, 0.3, 0.4],
                "ci_low": [0.0, 0.1, 0.2, 0.3],
                "ci_high": [0.2, 0.3, 0.4, 0.5],
            }
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            outputs = save_regression_reports({"Dictionary": estimates}, temp_dir)
            saved = pd.read_csv(outputs["table"], encoding="utf-8")

        self.assertEqual(
            dict(zip(saved["x"], saved["predictor"], strict=True)),
            {
                "harvard_full_call_tone_z": "Harvard · full call",
                "lm_negation_presentation_tone_z": "LM + negation · presentation",
                "custom_qa_answers_tone_z": "Custom · Q&A answers",
                "full_call_finbert_tone_z": "FinBERT · full call",
            },
        )
        self.assertTrue(saved["p"].isna().all())

    def test_writes_placeholder_plot_when_no_model_is_estimable(self) -> None:
        estimates = pd.DataFrame(
            [
                {
                    "outcome": "CAR01-ff3",
                    "x": "lm_full_call_tone_z",
                    "coef": float("nan"),
                    "ci_low": float("nan"),
                    "ci_high": float("nan"),
                }
            ]
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            outputs = save_regression_reports({"FinBERT": estimates}, temp_dir)
            self.assertEqual(len(outputs["plots"]), 1)
            self.assertTrue(Path(outputs["plots"][0]).is_file())

    def test_rejects_empty_or_incomplete_result_sets(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            with self.assertRaisesRegex(ValueError, "At least one regression result set"):
                save_regression_reports({}, temp_dir)
            with self.assertRaisesRegex(ValueError, "Dictionary results are missing columns"):
                save_regression_reports(
                    {"Dictionary": pd.DataFrame({"outcome": ["CAR01-ff3"]})}, temp_dir
                )


if __name__ == "__main__":
    unittest.main()
