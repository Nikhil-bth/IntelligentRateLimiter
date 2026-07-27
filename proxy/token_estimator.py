"""
Hand-rolled token estimation heuristic (no tokenizer libraries).

Goal: approximate how a BPE-style tokenizer (like the ones real LLM
providers use) would segment English prose, code, and JSON, using only
regex and arithmetic.

Approach
--------
1. Split the raw text into three kinds of atomic pieces: runs of letters,
   runs of digits, and individual punctuation/symbol characters. This
   mirrors how BPE tokenizers treat punctuation and symbols (each usually
   becomes its own token or its own token boundary) and code-like text
   (JSON braces, colons, brackets each behave as a separate token).
2. For letter-runs, split further on camelCase / snake_case-ish boundaries,
   since identifiers in code are usually tokenized as their sub-parts
   (e.g. "userId" -> "user" + "Id") rather than as one long word.
3. For each resulting sub-word, approximate sub-word tokenization by
   assuming ~4 characters per token for letters (the commonly cited average
   for English BPE tokenizers) and ~3 characters per token for digit runs
   (numbers tend to tokenize more granularly, often in chunks of 1-3
   digits).

This is a heuristic, not a real tokenizer, and the design doc discusses
where it over- or under-estimates.
"""
import math
import re

_ATOM_RE = re.compile(r"[A-Za-z]+|[0-9]+|[^\sA-Za-z0-9]")
_SUBWORD_RE = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|[A-Z]+")


def _split_identifier(word: str):
    """Split camelCase / PascalCase / plain words into sub-word chunks.
    snake_case is already split earlier because '_' is its own atom.
    """
    parts = _SUBWORD_RE.findall(word)
    return parts if parts else [word]


def estimate_tokens(text: str) -> int:
    if not text:
        return 0

    total = 0
    for atom in _ATOM_RE.findall(text):
        if atom.isalpha():
            for sub in _split_identifier(atom):
                total += max(1, math.ceil(len(sub) / 4))
        elif atom.isdigit():
            total += max(1, math.ceil(len(atom) / 3))
        else:
            # Punctuation / symbols (including JSON's {}[]:,"'), each
            # typically forms its own token.
            total += 1
    return total
