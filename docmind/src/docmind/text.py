"""Tokenisation shared by every retriever so scores are comparable."""
import re

STOPWORDS = frozenset(
    "a an the of to in on for and or is are was were be been it its this that these those "
    "with as by at from how what why when which who does do did can i you we they than then "
    "so if not no into over under between about their there has have had should would could "
    "use used using".split()
)
_TOKEN = re.compile(r"[a-z0-9]+")
_SUFFIXES = ("ingly", "ations", "ation", "ings", "ing", "edly", "ed", "ies", "es", "s", "ly")


def stem(word: str) -> str:
    """Tiny suffix stripper (no NLTK dependency)."""
    for suf in _SUFFIXES:
        if len(word) > len(suf) + 3 and word.endswith(suf):
            return word[: -len(suf)] + ("y" if suf == "ies" else "")
    return word


def tokenize(text: str) -> list[str]:
    return [stem(t) for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n\s*\n", text.strip())
    return [" ".join(p.split()) for p in parts if p and p.strip()]
