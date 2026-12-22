"""Deterministic sentiment aggregation and regression-frame preparation."""

from __future__ import annotations

import numpy as np
import pandas as pd


def score_text_basic(
    text: str, pos_words: set[str], neg_words: set[str], unc_words: set[str] | None = None
) -> tuple[int, int, int]:
    """Count dictionary matches in pre-cleaned whitespace-separated text."""
    positive = negative = uncertainty = 0
    for word in text.split():
        positive += word in pos_words
        negative += word in neg_words
        if unc_words is not None:
            uncertainty += word in unc_words
    return positive, negative, uncertainty


def tone_score(pos_count: int, neg_count: int, total_words: int) -> float:
    """Return normalized dictionary tone, or NaN when the denominator is empty."""
    if total_words == 0:
        return np.nan
    return (pos_count - neg_count) / total_words


def add_dictionary_scores(
    frame: pd.DataFrame,
    text_col: str,
    word_count_col: str,
    section_name: str,
    pos_words: set[str],
    neg_words: set[str],
    prefix: str,
    unc_words: set[str] | None = None,
) -> None:
    """Add positive, negative, tone, and optional uncertainty counts to a frame."""
    positive_counts: list[int] = []
    negative_counts: list[int] = []
    uncertainty_counts: list[int] = []
    tones: list[float] = []

    for text, word_count in zip(frame[text_col], frame[word_count_col], strict=True):
        positive, negative, uncertainty = score_text_basic(
            text, pos_words, neg_words, unc_words
        )
        positive_counts.append(positive)
        negative_counts.append(negative)
        uncertainty_counts.append(uncertainty)
        tones.append(tone_score(positive, negative, word_count))

    frame[f"{prefix}_{section_name}_pos"] = positive_counts
    frame[f"{prefix}_{section_name}_neg"] = negative_counts
    frame[f"{prefix}_{section_name}_tone"] = tones
    if unc_words is not None:
        frame[f"{prefix}_{section_name}_unc"] = uncertainty_counts


DEFAULT_SENTIMENT_VARS = (
    "harvard_presentation_tone",
    "harvard_qa_answers_tone",
    "harvard_full_call_tone",
    "harvard_negation_presentation_tone",
    "harvard_negation_qa_answers_tone",
    "harvard_negation_full_call_tone",
    "lm_presentation_tone",
    "lm_qa_answers_tone",
    "lm_full_call_tone",
    "lm_negation_presentation_tone",
    "lm_negation_qa_answers_tone",
    "lm_negation_full_call_tone",
    "custom_presentation_tone",
    "custom_qa_answers_tone",
    "custom_full_call_tone",
)


def build_regression_frame(
    frame: pd.DataFrame, sentiment_vars: tuple[str, ...] = DEFAULT_SENTIMENT_VARS
) -> pd.DataFrame:
    """Copy the analysis frame, derive log assets, and standardize sentiment columns."""
    result = frame.copy()
    result["log_atq"] = np.log(result["atq"].where(result["atq"] > 0))

    for column in sentiment_vars:
        mean_value = result[column].mean()
        std_value = result[column].std()
        result[f"{column}_z"] = (
            (result[column] - mean_value) / std_value
            if pd.notna(std_value) and std_value > 0
            else np.nan
        )
    return result
