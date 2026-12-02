import re
import unicodedata

_ATC_DIGIT_WORDS = {
    "tree": "three",
    "fower": "four",
    "fife": "five",
    "niner": "nine",
}
_DIGIT_WORDS = {
    "0": "zero",
    "1": "one",
    "2": "two",
    "3": "three",
    "4": "four",
    "5": "five",
    "6": "six",
    "7": "seven",
    "8": "eight",
    "9": "nine",
}
_ATC_DIGIT_WORD_PATTERN = re.compile(
    r"\b(?:tree|fower|fife|niner)\b",
    flags=re.IGNORECASE,
)
_NUMERIC_DECIMAL_POINT_PATTERN = re.compile(r"(?<=\d)\.(?=\d)")
_DIGIT_LETTER_BOUNDARY_PATTERN = re.compile(
    r"(?<=\d)(?=[^\W\d_])|(?<=[^\W\d_])(?=\d)"
)


def normalize_basic(text: str) -> str:
    """Normalize capitalization, punctuation and whitespace."""
    text = text.casefold()
    chars = []

    for char in text:
        category = unicodedata.category(char)
        if category.startswith("P"):
            chars.append(" ")
        else:
            chars.append(char)

    text = "".join(chars)

    return " ".join(text.split())


def _canonicalize_atc_digit_words(text: str) -> str:
    def replace_word(match: re.Match[str]) -> str:
        word = match.group()
        canonical = _ATC_DIGIT_WORDS[word.casefold()]
        if word.isupper():
            return canonical.upper()
        if word.istitle():
            return canonical.title()
        return canonical

    return _ATC_DIGIT_WORD_PATTERN.sub(replace_word, text)


def normalize_reference_for_metrics(text: str) -> str:
    """Canonicalize ATC digit pronunciations without changing other GT text."""
    return _canonicalize_atc_digit_words(text)


def normalize_prediction_for_metrics(text: str) -> str:
    """Format predictions like the GT and spell out numeric digits."""
    text = unicodedata.normalize("NFKD", text.casefold())
    text = "".join(
        char for char in text
        if not unicodedata.category(char).startswith("M")
    )
    text = _NUMERIC_DECIMAL_POINT_PATTERN.sub(" decimal ", text)
    text = normalize_basic(text)
    text = _canonicalize_atc_digit_words(text)
    text = _DIGIT_LETTER_BOUNDARY_PATTERN.sub(" ", text)
    text = re.sub(
        r"\d",
        lambda match: f" {_DIGIT_WORDS[str(unicodedata.digit(match.group()))]} ",
        text,
    )
    return " ".join(text.split())
