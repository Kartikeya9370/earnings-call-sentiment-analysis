import numpy as np
import pandas as pd
import pytest

from earnings_call_analysis.analysis import (
    add_dictionary_scores,
    build_regression_frame,
    score_text_basic,
    tone_score,
)
from earnings_call_analysis.preprocessing import add_clean_text_columns, prepare_finbert_frame


def test_preprocessing_cleans_text_counts_words_and_preserves_input():
    source = pd.DataFrame({"presentation_text": ["  Profit!\n rises  "]})
    cleaned = add_clean_text_columns(source, ["presentation_text"])
    finbert = prepare_finbert_frame(source, ["presentation_text"])

    assert cleaned.loc[0, "presentation_clean"] == "profit rises"
    assert cleaned.loc[0, "presentation_n_words"] == 2
    assert finbert.loc[0, "presentation_text"] == "Profit! rises"
    assert source.loc[0, "presentation_text"] == "  Profit!\n rises  "


def test_preprocessing_reports_missing_columns():
    with pytest.raises(ValueError, match="Missing text columns: missing"):
        add_clean_text_columns(pd.DataFrame({"present": []}), ["missing"])


def test_preprocessing_keeps_columns_without_text_suffix_and_treats_missing_as_empty():
    source = pd.DataFrame({"transcript": ["Sales grew.", None]})
    cleaned = add_clean_text_columns(source, ["transcript"])

    assert cleaned.loc[0, "transcript"] == "Sales grew."
    assert cleaned["transcript_clean"].tolist() == ["sales grew", ""]
    assert cleaned["transcript_n_words"].tolist() == [2, 0]


def test_sentiment_counts_overlap_and_zero_denominator_is_nan():
    assert score_text_basic("gain uncertain loss", {"gain"}, {"loss"}, {"uncertain"}) == (1, 1, 1)
    assert tone_score(2, 1, 4) == pytest.approx(0.25)
    assert np.isnan(tone_score(0, 0, 0))


def test_sentiment_aggregation_adds_deterministic_columns():
    frame = pd.DataFrame({"text": ["gain loss maybe", ""], "words": [3, 0]})
    add_dictionary_scores(frame, "text", "words", "call", {"gain"}, {"loss"}, "dict", {"maybe"})

    assert frame["dict_call_pos"].tolist() == [1, 0]
    assert frame["dict_call_neg"].tolist() == [1, 0]
    assert frame["dict_call_unc"].tolist() == [1, 0]
    assert frame.loc[0, "dict_call_tone"] == 0
    assert np.isnan(frame.loc[1, "dict_call_tone"])


def test_regression_frame_uses_sample_standard_deviation_and_handles_invalid_assets():
    frame = pd.DataFrame({"atq": [100.0, 0.0, -4.0], "tone": [1.0, 2.0, 3.0]})
    result = build_regression_frame(frame, ("tone",))

    assert result["log_atq"].iloc[0] == pytest.approx(np.log(100))
    assert result["log_atq"].iloc[1:].isna().all()
    assert result["tone_z"].tolist() == pytest.approx([-1.0, 0.0, 1.0])
    assert "tone_z" not in frame.columns
