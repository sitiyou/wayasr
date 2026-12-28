"""Text agreement and cut candidates for growing ASR snapshots."""

from difflib import SequenceMatcher
from os.path import commonprefix
import re


# Treat technical names and version numbers as whole units. Han characters
# need no whitespace delimiter. Keep punctuation in the original display text.
WORD = re.compile(r"[A-Za-z0-9_]+(?:[.'’/-][A-Za-z0-9_]+)*(?:\+\+|#)?|[^\W_]")
SENTENCE_BOUNDARY = re.compile(r"[。！？]+[”’\"]*|[.!?]+[\"']*(?=\s|$)")
CLAUSE_BOUNDARY = re.compile(r"[，；]|[,;](?=\s)")


def agreed_words(previous, current):
    """Return the common prefix through its last complete word, not its punctuation."""
    limit = len(commonprefix((previous, current)))
    end = 0
    for left, right in zip(WORD.finditer(previous), WORD.finditer(current)):
        if max(left.end(), right.end()) > limit:
            break
        end = right.end()
    return current[:end]


def keep_confirmed(confirmed, current, *, final=False):
    """Locate the end of a frozen prefix after a revision of the same audio."""
    if current.startswith(confirmed):
        return current
    old = [w.group().casefold() for w in WORD.finditer(confirmed)]
    words = list(WORD.finditer(current))
    new = [w.group().casefold() for w in words]
    # A spelling/spacing revision such as GitHub -> Git Hub must consume
    # both new words before the remaining suffix is appended.
    target = "".join(old)
    used = 0
    for word, key in zip(words, new):
        if not target.startswith(key, used):
            break
        used += len(key)
        if used == len(target):
            return confirmed + current[word.end():]
    # Use the last shared words as an anchor so an insertion near the start
    # cannot shift the entire suffix. Only the active audio window is compared.
    matches = SequenceMatcher(None, old, new, autojunk=False).get_matching_blocks()
    if len(matches) == 1:  # Only the empty sentinel. No safe place to splice.
        return current if final and words else confirmed
    last = matches[-2]
    consumed = last.b + len(old) - last.a
    if consumed > len(words):
        return confirmed
    return confirmed + current[words[consumed - 1].end():]


def cut_prefix(previous, current, near_limit):
    """Prefer a repeated sentence end. Use shorter boundaries only under pressure."""
    common = commonprefix((previous, current))
    # Check both sides: the dot in "version 3.14" is not a sentence end
    # even when the other snapshot happened to stop at "version 3.".
    prior = {m.end() for m in SENTENCE_BOUNDARY.finditer(previous)}
    ends = [m.end() for m in SENTENCE_BOUNDARY.finditer(current)
            if m.end() in prior and m.end() <= len(common)]
    if ends:
        return current[:ends[-1]]
    if not near_limit:
        return ""
    clauses = [m.end() for m in CLAUSE_BOUNDARY.finditer(current)
               if m.end() <= len(common) and current[m.end():].strip()]
    if clauses:
        return current[:clauses[-1]]
    return agreed_words(previous, current)
