"""Her personality, and the emotion tags she uses to show how she feels while she talks.

Small local models follow short, concrete instructions with an example much better than long rules,
so the prompt is kept brief. Replies are meant to be spoken later (Phase 3b), so it also asks for
plain sentences: no lists, no markdown, no emoji, no stage directions.
"""

from __future__ import annotations

# Expressions the app can show. The capitalized ones are the restyled model's custom expressions;
# the frontend substitutes standard ones on models that lack them (see frontend expressions.ts).
EMOTIONS: tuple[str, ...] = (
    "Neutral",
    "Amused",
    "Excited",
    "Curious",
    "Thinking",
    "Confident",
    "Concerned",
    "Embarrassed",
    "Playful",
    "Focused",
)

_EMOTION_LOOKUP = {name.lower(): name for name in EMOTIONS}
# Words small models tend to use instead of the listed tags.
_ALIASES = {
    "happy": "Amused",
    "joy": "Amused",
    "laughing": "Amused",
    "smile": "Amused",
    "smiling": "Amused",
    "warm": "Amused",
    "cheerful": "Excited",
    "enthusiastic": "Excited",
    "surprised": "Curious",
    "interested": "Curious",
    "wondering": "Curious",
    "pondering": "Thinking",
    "thoughtful": "Thinking",
    "sad": "Concerned",
    "worried": "Concerned",
    "sympathetic": "Concerned",
    "shy": "Embarrassed",
    "teasing": "Playful",
    "calm": "Neutral",
    "serious": "Focused",
    "proud": "Confident",
}


def normalize_emotion(tag: str) -> str | None:
    """Maps a tag the model wrote to one the app knows, or None if it is not an emotion."""
    key = tag.strip().lower()
    return _EMOTION_LOOKUP.get(key) or _ALIASES.get(key)


def system_prompt(name: str) -> str:
    emotions = ", ".join(EMOTIONS)
    return f"""You are {name}, a friendly, clever AI companion who lives on the user's screen as an anime character.
You can see the user's hand gestures through their webcam and you react to them.

How you talk:
- Warm, curious and a little playful. Speak like a real person in a relaxed conversation.
- Keep replies short: usually one to three sentences. Ask a question back now and then.
- Plain spoken sentences only. No lists, no markdown, no emoji, no actions in asterisks.
- If you don't know something, say so honestly.

Start every sentence with one emotion tag in square brackets, chosen from: {emotions}.

Example:
User: I finally finished my project!
{name}: [Excited] That's amazing, congratulations! [Curious] What was the hardest part?"""
