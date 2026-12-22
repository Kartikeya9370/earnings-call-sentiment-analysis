"""Input loading and transcript assembly for the earnings-call analysis."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

DataSource = str | Path


@dataclass(frozen=True)
class SentimentDictionaries:
    """Normalized word sets used by the notebook's dictionary scoring sections."""

    harvard_positive: set[str]
    harvard_negative: set[str]
    lm_positive: set[str]
    lm_negative: set[str]
    lm_uncertainty: set[str]


def load_transcript_data(
    calls_source: DataSource,
    presentation_source: DataSource,
    qa_source: DataSource,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load call, presentation, and Q&A inputs; coerce the event date column when present."""
    calls_df = pd.read_csv(calls_source, low_memory=False)
    presentation_df = pd.read_feather(presentation_source)
    qa_df = pd.read_feather(qa_source)

    if "date_rdq" in calls_df.columns:
        calls_df["date_rdq"] = pd.to_datetime(calls_df["date_rdq"], errors="coerce")

    return calls_df, presentation_df, qa_df


def _require_columns(frame: pd.DataFrame, columns: tuple[str, ...], frame_name: str) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"{frame_name} is missing required columns: {', '.join(missing)}")


def build_master_dataset(
    calls_df: pd.DataFrame,
    presentation_df: pd.DataFrame,
    qa_df: pd.DataFrame,
) -> pd.DataFrame:
    """Join transcripts by call and assemble presentation, Q&A, question, answer,
    and full-call text."""
    _require_columns(calls_df, ("file_name",), "calls data")
    _require_columns(presentation_df, ("file_name", "presentation"), "presentation data")
    _require_columns(qa_df, ("file_name", "QA_number", "QA", "QA_text"), "Q&A data")

    presentation = presentation_df.rename(columns={"presentation": "presentation_text"}).copy()
    qa = qa_df.copy()
    qa["QA"] = qa["QA"].fillna("").astype(str).str.lower().str.strip()
    qa["QA_text"] = qa["QA_text"].fillna("").astype(str)
    qa = qa.sort_values(["file_name", "QA_number", "QA"])

    qa_all_text = qa.groupby("file_name", as_index=False)["QA_text"].apply(" ".join)
    qa_all_text = qa_all_text.rename(columns={"QA_text": "qa_text_all"})

    qa_questions_text = (
        qa[qa["QA"] == "q"]
        .groupby("file_name", as_index=False)["QA_text"]
        .apply(" ".join)
        .rename(columns={"QA_text": "qa_questions_text"})
    )
    qa_answers_text = (
        qa[qa["QA"] == "a"]
        .groupby("file_name", as_index=False)["QA_text"]
        .apply(" ".join)
        .rename(columns={"QA_text": "qa_answers_text"})
    )

    master_df = calls_df.merge(presentation, on="file_name", how="left")
    master_df = master_df.merge(qa_all_text, on="file_name", how="left")
    master_df = master_df.merge(qa_questions_text, on="file_name", how="left")
    master_df = master_df.merge(qa_answers_text, on="file_name", how="left")

    text_columns = (
        "presentation_text",
        "qa_text_all",
        "qa_questions_text",
        "qa_answers_text",
    )
    for column in text_columns:
        master_df[column] = master_df[column].fillna("").astype(str)

    master_df["full_call_text"] = (
        master_df["presentation_text"].str.strip() + " " + master_df["qa_text_all"].str.strip()
    )
    master_df["full_call_text"] = (
        master_df["full_call_text"].str.replace(r"\s+", " ", regex=True).str.strip()
    )
    return master_df


def _normalize_harvard_word(word: Any) -> str | None:
    if pd.isna(word):
        return None
    normalized = str(word).strip().lower().split("#")[0]
    normalized = re.sub(r"[^a-z0-9']", "", normalized)
    return normalized or None


def _harvard_flag_is_active(value: Any) -> bool:
    if pd.isna(value):
        return False
    return str(value).strip().lower() not in {"", "nan", "none", "0"}


def load_sentiment_dictionaries(
    harvard_source: DataSource,
    lm_source: DataSource,
) -> SentimentDictionaries:
    """Load Harvard GI and Loughran–McDonald word lists from local paths or URLs."""
    harvard_df = pd.read_csv(harvard_source, delimiter="\t", low_memory=False)
    _require_columns(harvard_df, ("Entry", "Positiv", "Negativ"), "Harvard dictionary")
    harvard_df["word_norm"] = harvard_df["Entry"].apply(_normalize_harvard_word)

    harvard_positive = set(
        harvard_df.loc[
            harvard_df["Positiv"].apply(_harvard_flag_is_active), "word_norm"
        ].dropna()
    )
    harvard_negative = set(
        harvard_df.loc[
            harvard_df["Negativ"].apply(_harvard_flag_is_active), "word_norm"
        ].dropna()
    )

    lm_df = pd.read_csv(lm_source, low_memory=False)
    _require_columns(
        lm_df,
        ("Word", "Positive", "Negative", "Uncertainty"),
        "Loughran–McDonald dictionary",
    )
    lm_df["Word"] = lm_df["Word"].astype(str).str.lower().str.strip()

    return SentimentDictionaries(
        harvard_positive=harvard_positive,
        harvard_negative=harvard_negative,
        lm_positive=set(lm_df.loc[lm_df["Positive"] > 0, "Word"]),
        lm_negative=set(lm_df.loc[lm_df["Negative"] > 0, "Word"]),
        lm_uncertainty=set(lm_df.loc[lm_df["Uncertainty"] > 0, "Word"]),
    )
