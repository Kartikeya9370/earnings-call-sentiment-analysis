"""Reproducible regression result tables and coefficient plots."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RESULT_COLUMNS = (
    "outcome",
    "x",
    "n",
    "coef",
    "std_err",
    "ci_low",
    "ci_high",
    "t",
    "p",
    "r2",
    "adj_r2",
)


def _predictor_label(name: str) -> str:
    """Convert model variable names into readable plot labels."""
    variable = name.removesuffix("_tone_z")

    if variable.endswith("_finbert"):
        section = variable.removesuffix("_finbert")
        family = "FinBERT"
    else:
        section = variable
        if section.startswith("harvard_negation_"):
            section = section.removeprefix("harvard_negation_")
            family = "Harvard + negation"
        elif section.startswith("harvard_"):
            section = section.removeprefix("harvard_")
            family = "Harvard"
        elif section.startswith("lm_negation_"):
            section = section.removeprefix("lm_negation_")
            family = "LM + negation"
        elif section.startswith("lm_"):
            section = section.removeprefix("lm_")
            family = "LM"
        elif section.startswith("custom_"):
            section = section.removeprefix("custom_")
            family = "Custom"
        else:
            family = "Other"

    section = {
        "presentation": "presentation",
        "qa_answers": "Q&A answers",
        "full_call": "full call",
    }.get(section, section.replace("_", " "))
    return f"{family} · {section}"


def _combined_results(
    result_sets: Mapping[str, pd.DataFrame],
) -> pd.DataFrame:
    frames = []
    for source, frame in result_sets.items():
        required = ("outcome", "x", "coef", "ci_low", "ci_high")
        missing = [column for column in required if column not in frame]
        if missing:
            raise ValueError(f"{source} results are missing columns: {', '.join(missing)}")

        result = frame.copy()
        for column in RESULT_COLUMNS:
            if column not in result:
                result[column] = np.nan
        result["source"] = source
        result["predictor"] = result["x"].astype(str).map(_predictor_label)
        frames.append(result)

    if not frames:
        raise ValueError("At least one regression result set is required.")

    return pd.concat(frames, ignore_index=True).sort_values(
        ["outcome", "source", "p"], na_position="last"
    )


def save_regression_reports(
    result_sets: Mapping[str, pd.DataFrame],
    output_dir: str | Path = "outputs",
) -> dict[str, object]:
    """Save combined CSV results and one 95% coefficient plot per outcome."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    results = _combined_results(result_sets)
    table_path = output_path / "regression_results.csv"
    results.to_csv(table_path, index=False)

    plot_results = results[results["source"] != "Comparison"]
    plot_paths = []
    outcomes = sorted(results["outcome"].dropna().astype(str).unique())
    for outcome in outcomes:
        outcome_results = plot_results[plot_results["outcome"].astype(str) == outcome]
        estimates = outcome_results.dropna(subset=["coef", "ci_low", "ci_high"]).copy()
        estimates = estimates[np.isfinite(estimates[["coef", "ci_low", "ci_high"]]).all(axis=1)]
        estimates = estimates.sort_values("coef")

        fig_height = max(4.5, 0.38 * len(estimates) + 1.4)
        fig, axis = plt.subplots(figsize=(11, fig_height))
        if estimates.empty:
            axis.text(0.5, 0.5, "No estimable models for this outcome", ha="center", va="center")
            axis.set_yticks([])
        else:
            y_positions = np.arange(len(estimates))
            lower_error = np.maximum(0, estimates["coef"] - estimates["ci_low"])
            upper_error = np.maximum(0, estimates["ci_high"] - estimates["coef"])
            axis.errorbar(
                estimates["coef"],
                y_positions,
                xerr=np.vstack([lower_error, upper_error]),
                fmt="o",
                color="#2563eb",
                ecolor="#64748b",
                capsize=3,
            )
            axis.set_yticks(y_positions, estimates["predictor"])
        axis.axvline(0, color="#475569", linewidth=1, linestyle="--")
        axis.set_title(f"Sentiment coefficients · {outcome}")
        axis.set_xlabel("OLS coefficient (95% HC3 confidence interval)")
        axis.set_ylabel("Standardized sentiment predictor")
        axis.grid(axis="x", alpha=0.2)
        fig.tight_layout()

        filename = f"coefficients_{outcome.replace('/', '_').replace(' ', '_')}.png"
        plot_path = output_path / filename
        fig.savefig(plot_path, dpi=160, bbox_inches="tight")
        plt.close(fig)
        plot_paths.append(str(plot_path))

    return {"table": str(table_path), "plots": plot_paths}
