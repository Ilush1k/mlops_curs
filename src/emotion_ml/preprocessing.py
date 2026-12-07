import re

import contractions
import emoji
import pandas as pd

SMILE_MEANINGS = {
    ":)": "smiling face",
    ":-)": "smiling face",
    "=)": "smiling face",
    "=-)": "smiling face",
    ":(": "sad face",
    ":-(": "sad face",
    "=(": "sad face",
    "=-(": "sad face",
    ";)": "winking face",
    ";-)": "winking face",
    ";(": "sad face",
    ";-(": "sad face",
    ":3": "playful face",
    ":-3": "playful face",
    ":d": "laughing face",
    ":-d": "laughing face",
    ":p": "playful face",
    ":-p": "playful face",
    ":o": "surprised face",
    ":-o": "surprised face",
    ":|": "neutral face",
    ":-|": "neutral face",
    ":/": "uneasy face",
    ":-/": "uneasy face",
    ":'(": "crying face",
    ":'-(": "crying face",
    "<3": "loving heart",
    "^_^": "happy face",
    "-_-": "unamused face",
    "t_t": "crying face",
}

EXTRA_CONTRACTIONS = {
    "don t": "do not",
    "doesn t": "does not",
    "didn t": "did not",
    "isn t": "is not",
    "aren t": "are not",
    "wasn t": "was not",
    "weren t": "were not",
    "haven t": "have not",
    "hasn t": "has not",
    "hadn t": "had not",
    "can t": "can not",
    "couldn t": "could not",
    "won t": "will not",
    "wouldn t": "would not",
    "shan t": "shall not",
    "shouldn t": "should not",
    "mustn t": "must not",
    "needn t": "need not",
    "mightn t": "might not",
    "oughtn t": "ought not",
}

for _original, _replacement in EXTRA_CONTRACTIONS.items():
    contractions.add(_original, _replacement)

HTML_FRAGMENTS = (
    "a class post count link href",
    "a target blank",
    "a href",
    "img src",
    "rel nofollow",
    "class twitter",
    "href",
    "https",
    "http",
    "www",
)

NEGATIONS = {"not", "no", "never", "neither", "nor", "without"}
SKIP_WORDS = {
    "a",
    "an",
    "the",
    "very",
    "really",
    "so",
    "too",
    "quite",
    "feel",
    "be",
    "do",
    "seem",
    "look",
    "much",
    "more",
    "just",
}
BOUNDARIES = {"but", "however", "although", "though", "yet", "and", "or"}


def clean_source_rows(df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna(subset=["text", "emotion"])
    df = df.drop_duplicates()
    return df.drop_duplicates(subset="text", keep=False).copy()


def replace_emotions(text: str) -> str:
    parts = re.split(r"(https?://\S+|www\.\S+)", text, flags=re.IGNORECASE)
    for i in range(0, len(parts), 2):
        part = parts[i]
        part = re.sub(r"\bxd\b", " laughing face ", part, flags=re.IGNORECASE)
        for smile, meaning in SMILE_MEANINGS.items():
            part = part.replace(smile, f" {meaning} ")
        part = emoji.replace_emoji(
            part,
            replace=lambda chars, data: f" {data['en'].strip(':').replace('_', ' ')} ",
        )
        parts[i] = part
    return "".join(parts)


def expand_contractions(text: str) -> str:
    text = contractions.fix(text)
    text = re.sub(r"\bcannot\b", "can not", text)
    return text.lower()


def clean_links(text: str) -> str:
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text, flags=re.IGNORECASE)
    for fragment in HTML_FRAGMENTS:
        pattern = r"\b" + re.escape(fragment) + r"\b"
        text = re.sub(pattern, " ", text, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", text).strip()


def clean_letters(text: str) -> str:
    text = re.sub(r"[^a-z\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def join_negations(text: str) -> str:
    words = text.split()
    result = words.copy()
    for i, word in enumerate(words):
        if word in NEGATIONS:
            for j in range(i + 1, min(i + 5, len(words))):
                if words[j] in BOUNDARIES or words[j] in NEGATIONS:
                    break
                if words[j] not in SKIP_WORDS:
                    result[j] = f"{word}_{words[j]}"
                    break
    return " ".join(result)


def prepare_text(text: str) -> str:
    text = text.lower().replace("’", "'")
    text = replace_emotions(text)
    text = expand_contractions(text)
    text = clean_links(text)
    text = clean_letters(text)
    return join_negations(text)


def prepare_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    prepared = df.copy()
    prepared["prepared_text"] = prepared["text"].apply(prepare_text)
    prepared = prepared[prepared["prepared_text"].ne("")].copy()
    prepared = prepared.drop_duplicates(subset=["prepared_text", "emotion"])
    return prepared.drop_duplicates(subset="prepared_text", keep=False).reset_index(drop=True)
