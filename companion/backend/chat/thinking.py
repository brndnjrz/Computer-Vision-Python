"""What she is really doing while she thinks, and how sure she is when she answers.

Her face should follow her actual state, not a random animation: glancing up when she is asked to
remember something, a focused look when working something out, a tilt when weighing an opinion.
These are read from your message (before the model answers) and from her own sentences (as they
arrive), with simple word patterns. That is cheap and immediate, and a wrong guess only means a
slightly different thinking face.
"""

from __future__ import annotations

import re
from typing import Literal

# "looking": she is taking a close look at a camera frame (chat/looking.py), not reading your words.
ThinkingMode = Literal["recalling", "analyzing", "considering", "looking"]
Tone = Literal["unsure", "solved"]

_RECALLING = re.compile(
    r"\b(remember|recall|earlier|before|last time|yesterday|did i (tell|say|mention)|what did i|"
    r"you said|i told you|my name|what was|did i just|have i just|just now|"
    r"(a|one) (minute|moment|second) ago|(few|couple of) minutes ago|what did i (just )?(show|hold|do))\b",
    re.IGNORECASE,
)
_ANALYZING = re.compile(
    r"\b(explain|why|how (does|do|did|can|could|would|is|are)|calculate|compute|solve|compare|"
    r"difference between|what if|analy[sz]e|figure out|work out|prove|step by step)\b"
    r"|\d+\s*[-+*/x×]\s*\d+",
    re.IGNORECASE,
)
_CONSIDERING = re.compile(
    r"\b(should i|would you|do you think|what do you think|your opinion|do you prefer|which (is|one|would)|"
    r"is it better|worth it|recommend)\b",
    re.IGNORECASE,
)
# A long message is something to work through even without the usual words.
LONG_MESSAGE_WORDS = 30

_UNSURE = re.compile(
    r"\b(i'?m not (sure|certain)|not sure|i don'?t (really )?know|hard to say|maybe|perhaps|possibly|"
    r"i (guess|suppose)|might be|could be|not certain|unclear)\b",
    re.IGNORECASE,
)


def thinking_mode(message: str) -> ThinkingMode | None:
    """What kind of thinking your message asks for, or None for ordinary chat."""
    if _RECALLING.search(message):
        return "recalling"
    if _ANALYZING.search(message) or len(message.split()) >= LONG_MESSAGE_WORDS:
        return "analyzing"
    if _CONSIDERING.search(message):
        return "considering"
    return None


def sentence_tone(text: str, index: int, mode: ThinkingMode | None) -> Tone | None:
    """'unsure' when she hedges; 'solved' for the first sentence after working something out."""
    if _UNSURE.search(text):
        return "unsure"
    if index == 0 and mode == "analyzing":
        return "solved"
    return None
