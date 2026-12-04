"""A toy English grammar that answers: given the words so far, which words may come next?

An Earley parser over a small context-free grammar. Symbols that are keys of RULES are
nonterminals; symbols that are keys of a lexicon are word categories; anything else is a
literal token ("." "," "that"). Stand-in for GF until the loop is proven.
"""
from __future__ import annotations

from dataclasses import dataclass, field

START = "ANSWER"

RULES: dict[str, list[tuple[str, ...]]] = {
    "ANSWER": [("SENTS",)],
    "SENTS": [("S",), ("S", "SENTS")],
    "S": [("CL", ".")],
    "CL": [("NP", "VP"), ("CL", "CONJ", "CL"), ("CL", ",", "CONJ", "CL")],
    "NP": [
        ("PRON",),
        ("TERM",),
        ("DET", "NOM"),
        ("NOM",),
        ("NP", "PP"),
        ("NP", "that", "VP"),
        ("NP", "CONJ", "NP"),
    ],
    "NOM": [("N",), ("ADJP", "NOM")],
    "ADJP": [("ADJ",), ("ADV", "ADJ")],
    "VP": [
        ("V",),
        ("V", "NP"),
        ("V", "PRED"),
        ("COP", "PRED"),
        ("COP", "ADV", "PRED"),
        ("ADV", "V", "NP"),
        ("VP", "PP"),
        ("VP", "CONJ", "VP"),
    ],
    "PRED": [("ADJP",), ("NP",), ("PP",), ("PART", "PP"), ("PRED", "CONJ", "PRED")],
    "PP": [("P", "NP")],
}

LEXICON: dict[str, list[str]] = {
    "PRON": "it they this something".split(),
    "DET": "a an the this every some any its their one two".split(),
    "N": """
        curve curves shape shapes line lines path paths parabola parabolas graph graphs
        point points arc arch bowl dish mirror antenna ball object objects
        equation function square value number x y axis center side sides top bottom
        form way meaning word words thing things kind type mathematics math geometry
        physics motion gravity air light sun sky color colors water ground
        animal animals pet pets dog dogs cat cats person people home friend
        """.split(),
    "ADJ": """
        parabolic curved round symmetric smooth straight steep flat open
        upward downward mathematical geometric quadratic simple common same
        similar thrown blue red bright small large high low loyal friendly domestic
        """.split(),
    "ADV": "very usually often also always mostly exactly roughly not".split(),
    "V": """
        means describes refers has have looks curves opens bends rises falls
        forms follows makes shows relates scatters reaches lives barks
        """.split(),
    "COP": "is are".split(),
    "PART": "shaped curved related relating used formed given described defined".split(),
    "P": "of to like in with at from on by about as through".split(),
    "CONJ": "and or but".split(),
    "TERM": [],  # filled per question with words taken from it
}

CATEGORY_NAMES = {
    "PRON": "pronoun", "DET": "determiner", "N": "noun", "ADJ": "adjective",
    "ADV": "adverb", "V": "verb", "COP": "is/are", "PART": "participle",
    "P": "preposition", "CONJ": "conjunction", "TERM": "word from the question",
}


@dataclass(frozen=True)
class Item:
    lhs: str
    rhs: tuple[str, ...]
    dot: int
    origin: int

    def next(self) -> str | None:
        return self.rhs[self.dot] if self.dot < len(self.rhs) else None


@dataclass
class Grammar:
    rules: dict[str, list[tuple[str, ...]]] = field(default_factory=lambda: RULES)
    lexicon: dict[str, list[str]] = field(default_factory=lambda: {k: list(v) for k, v in LEXICON.items()})
    start: str = START

    def with_terms(self, terms: list[str]) -> "Grammar":
        lex = {k: list(v) for k, v in self.lexicon.items()}
        lex["TERM"] = list(dict.fromkeys(terms))
        return Grammar(self.rules, lex, self.start)

    def _matches(self, symbol: str, word: str) -> bool:
        if symbol in self.lexicon:
            return word in self.lexicon[symbol]
        return symbol == word

    def _chart(self, words: list[str]) -> list[set[Item]]:
        chart: list[set[Item]] = [set() for _ in range(len(words) + 1)]
        chart[0] = {Item("γ", (self.start,), 0, 0)}
        for i in range(len(words) + 1):
            agenda = list(chart[i])
            while agenda:
                item = agenda.pop()
                sym = item.next()
                new: list[Item] = []
                if sym is None:  # complete
                    for parent in list(chart[item.origin]):
                        if parent.next() == item.lhs:
                            new.append(Item(parent.lhs, parent.rhs, parent.dot + 1, parent.origin))
                elif sym in self.rules:  # predict
                    for rhs in self.rules[sym]:
                        new.append(Item(sym, rhs, 0, i))
                    # a nonterminal already completed at i (no epsilon rules, so only if origin == i: none)
                elif i < len(words) and self._matches(sym, words[i]):  # scan
                    chart[i + 1].add(Item(item.lhs, item.rhs, item.dot + 1, item.origin))
                for n in new:
                    if n not in chart[i]:
                        chart[i].add(n)
                        agenda.append(n)
            if i < len(words) and not chart[i + 1]:
                raise ValueError(f"not grammatical at word {i}: {words[i]!r} after {' '.join(words[:i])!r}")
        return chart

    def next_options(self, words: list[str]) -> tuple[dict[str, list[str]], bool]:
        """Allowed next words grouped by category ("literal" for punctuation and fixed words),
        and whether the answer may end here."""
        last = self._chart(words)[-1]
        groups: dict[str, list[str]] = {}
        for item in last:
            sym = item.next()
            if sym is None or sym in self.rules:
                continue
            if sym in self.lexicon:
                groups.setdefault(sym, [])
                for w in self.lexicon[sym]:
                    if w not in groups[sym]:
                        groups[sym].append(w)
            else:
                groups.setdefault("literal", [])
                if sym not in groups["literal"]:
                    groups["literal"].append(sym)
        can_stop = Item("γ", (self.start,), 1, 0) in last
        return {k: v for k, v in groups.items() if v}, can_stop
