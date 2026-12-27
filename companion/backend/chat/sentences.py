"""Turns the model's streamed text into clean sentences, each with the emotion it was tagged with.

The model writes something like "[Amused] Ha, good one! [Curious] Where did you hear it?" a few
characters at a time. As soon as a sentence is complete it is handed on, so the app (and later her
voice) can start on it while the rest is still being written.

Small models are not perfectly obedient, so this is forgiving:
- a sentence without a tag keeps the emotion of the one before it;
- unknown tags ("[laughs]") and actions in asterisks ("*smiles*") are dropped from the text;
- markdown symbols and emoji are removed, because the text will be spoken.

To make her start talking sooner, the first sentence of a reply can be handed on at a comma (or
semicolon, colon, dash) once it has a few words: her voice starts on that clause while the model is
still writing the rest. Later sentences don't need this; they are voiced while earlier ones play.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from chat.persona import normalize_emotion

_TAG = re.compile(r"\[([^\[\]\n]{1,24})\]")
# End of a sentence: . ! ? or an ellipsis, optionally followed by closing quotes or brackets,
# then whitespace. Requiring whitespace keeps "3.5" and "e.g" in one piece until the next word.
_SENTENCE_END = re.compile(r"[.!?\u2026]+[\"'\u201d\u2019)]*\s+")
_BOLD = re.compile(r"(\*\*|__)(.+?)\1")  # **word** is emphasis, keep the word
_ACTION = re.compile(r"\*[^*\n]{1,60}\*")  # *smiles* is a stage direction, drop it
_MARKDOWN = re.compile(r"[*_`#>~]|^\s*[-\u2022]\s+", re.MULTILINE)
# Emoji and pictographs, which a speech engine would read out or stumble on.
_EMOJI = re.compile("[\U0001f000-\U0001faff\u2600-\u27bf\ufe0f\u200d]")
_SPACES = re.compile(r"\s+")
# End of a clause: a comma, semicolon, colon or dash followed by a space ("1,000" stays whole).
_CLAUSE_END = re.compile(r"[,;:\u2014]\s+")


@dataclass(frozen=True)
class Sentence:
    text: str
    emotion: str | None


class SentenceSplitter:
    def __init__(self, first_clause_words: int = 0) -> None:
        """`first_clause_words`: hand on the first sentence at a clause break once it has this many
        words (0 = never split at clauses)."""
        self._buffer = ""
        self._emotion: str | None = None
        self._first_clause_words = first_clause_words
        self._handed_on = 0

    def feed(self, text: str) -> list[Sentence]:
        """Add streamed text. Returns any sentences that are now complete."""
        self._buffer += text
        out: list[Sentence] = []
        while (cut := self._boundary()) is not None:
            piece, self._buffer = self._buffer[:cut], self._buffer[cut:]
            sentence = self._clean(piece)
            if sentence:
                out.append(sentence)
                self._handed_on += 1
        return out

    def finish(self) -> list[Sentence]:
        """The stream ended. Returns whatever is left as a final sentence."""
        piece, self._buffer = self._buffer, ""
        sentence = self._clean(piece)
        return [sentence] if sentence else []

    def _boundary(self) -> int | None:
        """Where the first complete sentence in the buffer ends, if there is one."""
        candidates: list[int] = []
        if match := _SENTENCE_END.search(self._buffer):
            candidates.append(match.end())
        if (newline := self._buffer.find("\n")) >= 0:
            candidates.append(newline + 1)
        # A new tag after some words also starts a new sentence, even without punctuation.
        for match in _TAG.finditer(self._buffer):
            if self._buffer[: match.start()].strip() and not _TAG.fullmatch(self._buffer[: match.start()].strip()):
                if normalize_emotion(match.group(1)):
                    candidates.append(match.start())
                    break
        if self._handed_on == 0 and self._first_clause_words > 0:
            for match in _CLAUSE_END.finditer(self._buffer):
                if len(_TAG.sub(" ", self._buffer[: match.start()]).split()) >= self._first_clause_words:
                    candidates.append(match.end())
                    break
        return min(candidates) if candidates else None

    def _clean(self, piece: str) -> Sentence | None:
        emotion = None
        for match in _TAG.finditer(piece):
            emotion = normalize_emotion(match.group(1))
            if emotion:
                break
        if emotion:
            self._emotion = emotion
        text = _TAG.sub(" ", piece)
        text = _BOLD.sub(r"\2", text)
        text = _ACTION.sub(" ", text)
        text = _MARKDOWN.sub("", text)
        text = _EMOJI.sub("", text)
        text = _SPACES.sub(" ", text).strip()
        if not any(ch.isalnum() for ch in text):
            return None
        return Sentence(text=text, emotion=self._emotion)
