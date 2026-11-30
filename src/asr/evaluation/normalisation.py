import re
import unicodedata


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
