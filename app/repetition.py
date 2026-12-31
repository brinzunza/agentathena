"""
Noticing that a model is stuck repeating itself.

Small local models sometimes fall into a loop: the same line, or the same few lines, over and over until the
output limit, which for a reply that gets continued is a very long time. LoopGuard watches a reply as it streams
and says when that has happened, and what is worth keeping of it.
"""

import re
from typing import Optional

# How much of the end of a reply has to be one passage repeated before it counts as a loop. Long enough that a
# table, a list of similar items or a deliberate refrain doesn't.
MIN_LOOP_CHARS = 800
MIN_REPEATS = 5
# The longest passage recognised as repeating
MAX_UNIT_CHARS = 1200
# The reply is looked at again each time it has grown by this much, not on every token
CHECK_EVERY_CHARS = 200
_PROBE_CHARS = 24

LOOP_NOTICE = ("the model got stuck repeating itself, so this reply was stopped and the repeats were removed. it may be "
               "incomplete: try rewording the question, or a larger model.")

# "12. " at the start of a line: a loop written as a numbered list differs only in this
_LIST_NUMBER = re.compile(r"^[ \t]*\d+[.)][ \t]", re.MULTILINE)


def _without_list_numbers(text: str):
    """The text with list numbers left out, and where each remaining character was in the original."""
    kept, positions, at = [], [], 0
    for match in _LIST_NUMBER.finditer(text):
        kept.append(text[at:match.start()])
        positions.extend(range(at, match.start()))
        at = match.end()
    kept.append(text[at:])
    positions.extend(range(at, len(text)))
    return "".join(kept), positions


def loop_end(text: str) -> Optional[int]:
    """
    Where to cut a text that ends in one passage repeated over and over, so the passage is kept once.
    None when it doesn't end that way.
    """
    plain, positions = _without_list_numbers(text)
    size = len(plain)
    if size < MIN_LOOP_CHARS:
        return None
    probe = plain[-_PROBE_CHARS:]
    before = size - 1
    while True:
        # Each earlier place the last few characters appear suggests a period: how far back it is
        found = plain.rfind(probe, 0, before + _PROBE_CHARS - 1)
        if found < 0:
            return None
        before = found
        period = size - _PROBE_CHARS - found
        if period > MAX_UNIT_CHARS:
            return None
        if period <= 0:
            continue
        start = size - period
        while start > 0 and plain[start - 1] == plain[start - 1 + period]:
            start -= 1
        if size - start >= max(MIN_LOOP_CHARS, MIN_REPEATS * period):
            break
    if not any(char.isalnum() for char in plain[start:start + period]):
        return None             # a ruler of dashes, or blank padding
    end = start + period
    if "\n" in plain[start:end]:
        end = plain.find("\n", end)         # finish the line it is in the middle of (there is one more: it repeats)
    return positions[end]


class LoopGuard:
    """Feed it the reply as it streams; it answers with the reply to keep once the model is stuck."""

    def __init__(self, text: str = ""):
        self.text = text
        self._checked = len(text)

    def feed(self, text: str) -> Optional[str]:
        self.text += text
        if len(self.text) - self._checked < CHECK_EVERY_CHARS:
            return None
        self._checked = len(self.text)
        end = loop_end(self.text)
        return None if end is None else self.text[:end].rstrip()
