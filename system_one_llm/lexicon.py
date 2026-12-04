"""WordNet 3.0 as a word source: the noun hierarchy to walk down, and a list of common adjectives.

Reads the dictionary files from $WORDNET_DICT (set by the flake's dev shell). Only words and the
hierarchy are used, never WordNet's definitions (glosses): the model has to supply the meaning.
"""
from __future__ import annotations

import json
import os
import re
from functools import lru_cache
from pathlib import Path

from nltk.corpus.reader.wordnet import Synset, WordNetCorpusReader

CACHE = Path(__file__).resolve().parent.parent / ".cache" / "wordnet-subtree.json"

# frequent "adjectives" that are really quantities or determiners
ADJ_STOP = set(
    """many much more most few own whole another enough other such same several various certain
    less least next last first second third latter former able present all some any each every
    one two three four five six seven eight nine ten eleven twelve hundred thousand""".split()
)


class _Reader(WordNetCorpusReader):
    # nltk compares the loaded WordNet with its own downloaded copy, only for the multilingual
    # functions; we read the Princeton files directly and do not use those
    def map_wn(self, version="wordnet"):
        return None


@lru_cache(None)
def wordnet() -> WordNetCorpusReader:
    path = os.environ.get("WORDNET_DICT")
    if not path:
        raise RuntimeError("WORDNET_DICT is not set: run inside `nix develop`")
    return _Reader(path, None)


def name(s: Synset) -> str:
    return s.lemmas()[0].name().replace("_", " ")


def synonyms(s: Synset) -> list[str]:
    return [l.name().replace("_", " ") for l in s.lemmas()]


@lru_cache(None)
def _subtree() -> dict[str, tuple[int, int]]:
    """For every noun synset: (frequency of all words in its subtree, number of synsets in it).
    Takes ~20 s to compute, so it is cached in .cache/."""
    if CACHE.exists():
        return {k: tuple(v) for k, v in json.loads(CACHE.read_text()).items()}
    wn = wordnet()
    out: dict[str, tuple[int, int]] = {}

    def walk(s: Synset) -> tuple[int, int]:
        if s.name() in out:
            return out[s.name()]
        count, size = sum(l.count() for l in s.lemmas()), 1
        for h in s.hyponyms():
            c, z = walk(h)
            count, size = count + c, size + z
        out[s.name()] = (count, size)
        return out[s.name()]

    walk(wn.synset("entity.n.01"))
    CACHE.parent.mkdir(exist_ok=True)
    CACHE.write_text(json.dumps(out))
    return out


def children(s: Synset, limit: int, blocked: set[str] = frozenset()) -> list[Synset]:
    """The `limit` most common narrower words: by frequency in their subtree, then subtree size.
    Specific named things (instances, e.g. Bill Gates under entrepreneur) are never included."""
    sub = _subtree()
    kids = [k for k in s.hyponyms() if not blocked & {w.lower() for w in synonyms(k)}]
    kids.sort(key=lambda k: sub.get(k.name(), (0, 0)), reverse=True)
    return kids[:limit]


@lru_cache(None)
def adjectives(limit: int = 300) -> list[str]:
    """The most frequent plain adjectives (no numbers, quantities or capitalized words)."""
    wn = wordnet()
    best: dict[str, int] = {}
    for pos in ("a", "s"):
        for s in wn.all_synsets(pos):
            for l in s.lemmas():
                w = l.name()
                if not re.fullmatch(r"[a-z][a-z-]{2,}", w) or w in ADJ_STOP:
                    continue
                best[w] = best.get(w, 0) + l.count()
    return sorted(best, key=lambda w: -best[w])[:limit]
