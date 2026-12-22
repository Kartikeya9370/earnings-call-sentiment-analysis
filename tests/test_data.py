"""Tests for transcript loading, transcript assembly, and dictionary loading."""

import pandas as pd
import pytest

from earnings_call_analysis.data import (
    build_master_dataset,
    load_sentiment_dictionaries,
    load_transcript_data,
)


def _qa_frame() -> pd.DataFrame:
    # Rows are deliberately out of order; labels have mixed case and padding.
    return pd.DataFrame(
        {
            "file_name": ["call_a", "call_a", "call_a"],
            "QA_number": [3, 1, 2],
            "QA": [" Q", "q", "A "],
            "QA_text": ["Second question?", "First question?", "First answer."],
        }
    )


def test_build_master_dataset_assembles_sections_in_transcript_order():
    calls = pd.DataFrame({"file_name": ["call_a", "call_b"], "surp": [0.1, -0.2]})
    presentation = pd.DataFrame(
        {"file_name": ["call_a"], "presentation": ["Opening\n  remarks."]}
    )

    master = build_master_dataset(calls, presentation, _qa_frame()).set_index("file_name")

    assert len(master) == 2
    assert master.loc["call_a", "surp"] == pytest.approx(0.1)
    assert master.loc["call_a", "qa_text_all"] == (
        "First question? First answer. Second question?"
    )
    assert master.loc["call_a", "qa_questions_text"] == "First question? Second question?"
    assert master.loc["call_a", "qa_answers_text"] == "First answer."
    assert master.loc["call_a", "full_call_text"] == (
        "Opening remarks. First question? First answer. Second question?"
    )


def test_build_master_dataset_fills_calls_without_transcripts_with_empty_text():
    calls = pd.DataFrame({"file_name": ["call_a", "call_b"]})
    presentation = pd.DataFrame({"file_name": ["call_a"], "presentation": ["Remarks."]})

    master = build_master_dataset(calls, presentation, _qa_frame()).set_index("file_name")

    for column in (
        "presentation_text",
        "qa_text_all",
        "qa_questions_text",
        "qa_answers_text",
        "full_call_text",
    ):
        assert master.loc["call_b", column] == ""


def test_build_master_dataset_reports_missing_columns():
    calls = pd.DataFrame({"file_name": ["call_a"]})
    presentation = pd.DataFrame({"file_name": ["call_a"], "presentation": ["Remarks."]})
    qa = _qa_frame().drop(columns="QA_text")

    with pytest.raises(ValueError, match="Q&A data is missing required columns: QA_text"):
        build_master_dataset(calls, presentation, qa)


def test_load_transcript_data_reads_inputs_and_coerces_event_dates(tmp_path):
    calls_path = tmp_path / "calls.csv"
    presentation_path = tmp_path / "presentation.feather"
    qa_path = tmp_path / "qa.feather"
    pd.DataFrame(
        {"file_name": ["call_a", "call_b"], "date_rdq": ["2020-01-31", "not a date"]}
    ).to_csv(calls_path, index=False)
    pd.DataFrame({"file_name": ["call_a"], "presentation": ["Remarks."]}).to_feather(
        presentation_path
    )
    _qa_frame().to_feather(qa_path)

    calls, presentation, qa = load_transcript_data(calls_path, presentation_path, qa_path)

    assert pd.api.types.is_datetime64_any_dtype(calls["date_rdq"])
    assert calls.loc[0, "date_rdq"] == pd.Timestamp("2020-01-31")
    assert pd.isna(calls.loc[1, "date_rdq"])
    assert presentation.shape == (1, 2)
    assert len(qa) == 3


def test_load_sentiment_dictionaries_normalizes_and_filters_words(tmp_path):
    harvard_path = tmp_path / "harvard.txt"
    harvard_path.write_text(
        "Entry\tPositiv\tNegativ\n"
        "ABLE\tPositiv\t\n"
        "GOOD#1\tPositiv\t\n"
        "GOOD#2\tPositiv\t\n"
        "ABOUT#1\t\t\n"
        "ABANDON\t\tNegativ\n"
        "CAN'T\t\tNegativ\n",
        encoding="utf-8",
    )
    lm_path = tmp_path / "lm.csv"
    # LM marks words removed from a category with a negative year.
    lm_path.write_text(
        "Word,Positive,Negative,Uncertainty\n"
        "ABLE,2009,0,0\n"
        "LOSS,0,2009,0\n"
        "MAYBE,0,0,2009\n"
        "REMOVED,-2020,0,0\n",
        encoding="utf-8",
    )

    dictionaries = load_sentiment_dictionaries(harvard_path, lm_path)

    assert dictionaries.harvard_positive == {"able", "good"}
    assert dictionaries.harvard_negative == {"abandon", "can't"}
    assert dictionaries.lm_positive == {"able"}
    assert dictionaries.lm_negative == {"loss"}
    assert dictionaries.lm_uncertainty == {"maybe"}


def test_load_sentiment_dictionaries_reports_missing_columns(tmp_path):
    harvard_path = tmp_path / "harvard.txt"
    harvard_path.write_text("Entry\tPositiv\nABLE\tPositiv\n", encoding="utf-8")
    lm_path = tmp_path / "lm.csv"
    lm_path.write_text("Word,Positive,Negative,Uncertainty\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Harvard dictionary is missing required columns"):
        load_sentiment_dictionaries(harvard_path, lm_path)
