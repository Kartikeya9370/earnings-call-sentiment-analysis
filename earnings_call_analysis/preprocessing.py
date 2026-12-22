"""Reusable text preprocessing for dictionary and FinBERT analysis."""

from __future__ import annotations

import re
from collections.abc import Sequence

import pandas as pd

DEFAULT_TEXT_COLUMNS = (
    "presentation_text",
    "qa_answers_text",
    "full_call_text",
)


def clean_text(text: object) -> str:
    """Lowercase text, remove punctuation, and collapse whitespace for dictionary matching."""
    text = str(text).lower()
    text = re.sub(r"[\r\n]+", " ", text)
    text = re.sub(r"[^a-z0-9'\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def count_words(text: str) -> int:
    """Count whitespace-separated words, returning zero for empty input."""
    return len(text.split()) if text else 0


def add_clean_text_columns(
    frame: pd.DataFrame,
    text_columns: Sequence[str] = DEFAULT_TEXT_COLUMNS,
) -> pd.DataFrame:
    """Return a copy with normalized text and corresponding word-count columns.

    ``presentation_text`` produces ``presentation_clean`` and ``presentation_n_words``.
    Columns without a ``_text`` suffix keep their full name as the prefix, so the
    source column is never overwritten. Missing text is treated as empty.
    """
    result = frame.copy()
    missing = [column for column in text_columns if column not in result.columns]
    if missing:
        raise ValueError(f"Missing text columns: {', '.join(missing)}")

    for column in text_columns:
        base = column.removesuffix("_text")
        cleaned_column = f"{base}_clean"
        count_column = f"{base}_n_words"
        result[cleaned_column] = result[column].fillna("").apply(clean_text)
        result[count_column] = result[cleaned_column].apply(count_words)
    return result


def light_clean_text(text: object) -> str:
    """Preserve punctuation for FinBERT while removing line breaks and excess whitespace."""
    text = str(text)
    text = re.sub(r"[\r\n]+", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def prepare_finbert_frame(
    frame: pd.DataFrame,
    text_columns: Sequence[str] = DEFAULT_TEXT_COLUMNS,
) -> pd.DataFrame:
    """Copy a dataframe and normalize transcript fields for FinBERT inference."""
    result = frame.copy()
    missing = [column for column in text_columns if column not in result.columns]
    if missing:
        raise ValueError(f"Missing FinBERT text columns: {', '.join(missing)}")

    for column in text_columns:
        result[column] = result[column].fillna("").astype(str).apply(light_clean_text)
    return result
