import pandas as pd

from emotion_ml.preprocessing import clean_source_rows, prepare_dataframe, prepare_text


def test_prepare_text_cleans_links_contractions_smiles_and_negations():
    text = "I don't feel happy :( https://example.com <b>now</b>"
    result = prepare_text(text)
    assert "http" not in result
    assert "example" not in result
    assert "not_happy" in result
    assert "sad face" in result


def test_prepare_text_handles_empty_and_punctuation():
    assert prepare_text("12345 !!! ???") == ""


def test_clean_source_rows_drops_duplicates_and_conflicts():
    df = pd.DataFrame(
        {
            "text": ["hi", "hi", "same", "same", None],
            "emotion": ["joy", "joy", "joy", "anger", "sadness"],
        }
    )
    cleaned = clean_source_rows(df)
    assert list(cleaned["text"]) == ["hi"]
    assert list(cleaned["emotion"]) == ["joy"]


def test_prepare_dataframe_filters_empty_and_conflicts():
    df = pd.DataFrame(
        {
            "text": ["I am happy!", "!!!", "So sad", "So sad!"],
            "emotion": ["joy", "joy", "sadness", "anger"],
        }
    )
    prepared = prepare_dataframe(df)
    assert list(prepared["prepared_text"]) == ["i am happy"]
    assert list(prepared["emotion"]) == ["joy"]
