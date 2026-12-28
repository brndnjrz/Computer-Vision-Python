"""When you ask her to remember something ("remember that my sister's name is Ana").

It is saved right away, pinned, worded about you ("Their sister's name is Ana."). This is done with
word patterns, not the model, so it is instant and can't be misheard as something else. Questions
("do you remember my name?") and reminiscing ("remember when we...") are not requests.
"""

from __future__ import annotations

import re

_REQUEST = re.compile(
    r"^(?:(?:hey|ok|okay|so|and|also|oh|please|nova)[,!]?\s+)*"
    r"(?:(?:can|could|will|would) you\s+)?(?:please\s+)?"
    r"(?:remember|don'?t forget|do not forget|keep in mind|make a note|note down)"
    r"(?:\s+(?:this|that))?[:,]?\s+(?:(?:that|this)[:,]?\s+)?(?P<fact>.+)$",
    re.IGNORECASE | re.DOTALL,
)
# "remember when we...", "remember me?", "remember what I said?" are not things to save.
_NOT_A_FACT = re.compile(r"^(when|how|what|who|where|why|if|whether|the time|me|us|it|to)\b", re.IGNORECASE)
MIN_FACT_WORDS = 3

# Your words, turned around to be about you.
_SWAPS = {
    "i": "they",
    "i'm": "they're",
    "im": "they're",
    "i've": "they've",
    "i'll": "they'll",
    "i'd": "they'd",
    "my": "their",
    "me": "them",
    "mine": "theirs",
    "myself": "themselves",
    # "we" and "our" are the user and the people in their life, not her.
    "we": "they",
    "we're": "they're",
    "our": "their",
    "us": "them",
}
# After "I" the verb changes too: "I am" -> "they are", "I was" -> "they were".
_AFTER_I = {"am": "are", "was": "were", "'m": "are", "have": "have", "do": "do"}
_WORD = re.compile(r"[A-Za-z']+|[^A-Za-z']+")


def remember_request(text: str) -> str | None:
    """The thing to remember, about you in the third person, or None if this isn't a request."""
    cleaned = text.strip().replace("\u2019", "'")
    if cleaned.endswith("?"):
        return None
    match = _REQUEST.match(cleaned)
    if not match:
        return None
    fact = match.group("fact").strip().strip(".!").strip()
    if _NOT_A_FACT.match(fact) or len(fact.split()) < MIN_FACT_WORDS:
        return None
    return third_person(fact)


def third_person(text: str) -> str:
    """'my sister is called Ana' -> 'Their sister is called Ana.'"""
    out: list[str] = []
    previous = ""
    for token in _WORD.findall(text):
        lower = token.lower()
        if not token[0].isalpha():
            out.append(token)
            continue
        if previous == "i" and lower in _AFTER_I:
            word = _AFTER_I[lower]
        else:
            word = _SWAPS.get(lower, token)
        out.append(word)
        previous = lower
    result = "".join(out).strip()
    result = result[0].upper() + result[1:] if result else result
    return result if result.endswith((".", "!")) else result + "."
