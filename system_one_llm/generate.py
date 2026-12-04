"""Generate an answer word by word: the grammar proposes the next words, jevos picks one.

    python -m system_one_llm.generate "what is the meaning of parabolic?"

Each step is a knockout over the grammatical next words: one request asks a choice question
per group of up to 26 words, then a final choice among the group winners, punctuation and STOP.
"""
from __future__ import annotations

import argparse
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

from .grammar import CATEGORY_NAMES, Grammar
from .jevos import MAX_OPTIONS, Jevos

STOP = "STOP"
SPECIAL = {  # options that always reach the final round, with a description for the model
    STOP: "the answer is already complete, stop writing",
    ".": "a full stop, ending the sentence",
    ",": "a comma",
}
INSTRUCTIONS = (
    "Which option is the best next word for the answer so far, so that the finished answer "
    "correctly answers the question?"
)
FINAL_INSTRUCTIONS = INSTRUCTIONS + " Choose STOP only if the answer so far is already complete."

QUESTION_STOPWORDS = set(
    """what is the meaning of a an why how does do are who where when which define definition
    explain mean means word term""".split()
)


def question_terms(question: str) -> list[str]:
    words = re.findall(r"[a-z]+", question.lower())
    return [w for w in words if w not in QUESTION_STOPWORDS]


def render(words: list[str]) -> str:
    out, cap = "", True
    for w in words:
        if w in {".", ","}:
            out += w
            cap = w == "."
        else:
            out += (" " if out else "") + (w.capitalize() if cap else w)
            cap = False
    return out


def chunk(cands: list[tuple[str, str]], size: int) -> list[list[tuple[str, str]]]:
    """Pack (word, category) candidates into groups of at most `size`, keeping categories together
    where they fit, so each group is a coherent set of alternatives."""
    by_cat: dict[str, list[tuple[str, str]]] = {}
    for c in cands:
        by_cat.setdefault(c[1], []).append(c)
    pieces: list[list[tuple[str, str]]] = []
    for items in by_cat.values():
        for i in range(0, len(items), size):
            pieces.append(items[i : i + size])
    pieces.sort(key=len, reverse=True)
    groups: list[list[tuple[str, str]]] = []
    for p in pieces:  # first-fit decreasing
        for g in groups:
            if len(g) + len(p) <= size:
                g.extend(p)
                break
        else:
            groups.append(list(p))
    return groups


@dataclass
class Step:
    prefix: str
    rounds: list[dict] = field(default_factory=list)
    chosen: str = ""
    seconds: float = 0.0


class Generator:
    def __init__(self, jevos: Jevos, grammar: Grammar, verbose: bool = True, mode: str = "word"):
        self.jevos = jevos
        self.grammar = grammar
        self.verbose = verbose
        self.mode = mode  # "word": options are bare words; "continuation": each option shows the answer it makes

    def describe(self, words: list[str], w: str) -> str | None:
        if self.mode == "continuation":
            if w == STOP:
                return f'stop here; the final answer is "{render(words)}"'
            return f'the answer continues as "{render(words + [w])} ..."'
        return SPECIAL.get(w)

    def state(self, question: str, words: list[str]) -> str:
        return f'Question: {question}\nAnswer so far: "{render(words)}"'

    def pick(self, question: str, words: list[str], step: Step) -> str:
        groups, can_stop = self.grammar.next_options(words)
        cands: list[tuple[str, str]] = []
        seen: set[str] = set()
        specials: list[str] = [STOP] if can_stop else []
        for cat, ws in groups.items():
            for w in ws:
                if w in seen:
                    continue
                seen.add(w)
                if w in SPECIAL:
                    specials.append(w)
                else:
                    cands.append((w, cat))
        state = self.state(question, words)

        # knockout rounds until the winners and the specials fit one final question
        while len(cands) + len(specials) > MAX_OPTIONS:
            gs = chunk(cands, MAX_OPTIONS)
            asked = {f"g{i}": g for i, g in enumerate(gs) if len(g) > 1}
            winners = [g[0] for g in gs if len(g) == 1]
            if asked:
                answers = self.jevos.choices(
                    state, {qid: (INSTRUCTIONS, {w: self.describe(words, w) for w, _ in g}) for qid, g in asked.items()}
                )
                cat_of = {w: c for w, c in cands}
                for qid, a in answers.items():
                    winners.append((a.choice, cat_of[a.choice]))
                    step.rounds.append({"kind": "group", "probabilities": a.probabilities, "pick": a.choice})
            cands = winners

        options: dict[str, str | None] = {w: self.describe(words, w) for w, _ in cands}
        options.update({s: self.describe(words, s) for s in specials})
        if len(options) == 1:
            return next(iter(options))
        a = self.jevos.choices(state, {"final": (FINAL_INSTRUCTIONS, options)})["final"]
        step.rounds.append({"kind": "final", "probabilities": a.probabilities, "pick": a.choice, "confidence": a.confidence})
        return a.choice

    def generate(self, question: str, max_words: int = 40, trace_path: Path | None = None) -> str:
        self.grammar = self.grammar.with_terms(question_terms(question))
        words: list[str] = []
        trace = open(trace_path, "w") if trace_path else None
        try:
            for _ in range(max_words):
                step = Step(prefix=render(words))
                t = time.perf_counter()
                w = self.pick(question, words, step)
                step.chosen, step.seconds = w, time.perf_counter() - t
                if trace:
                    trace.write(json.dumps(step.__dict__) + "\n")
                    trace.flush()
                if self.verbose:
                    final = step.rounds[-1] if step.rounds else {}
                    top = sorted(final.get("probabilities", {}).items(), key=lambda kv: -kv[1])[:4]
                    top_s = "  ".join(f"{k}={v:.2f}" for k, v in top)
                    print(f"[{step.seconds:5.2f}s] {w!r:14} | final: {top_s}")
                if w == STOP:
                    break
                words.append(w)
        finally:
            if trace:
                trace.close()
        return render(words)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("question")
    ap.add_argument("--max-words", type=int, default=40)
    ap.add_argument("--url", default="http://127.0.0.1:8017")
    ap.add_argument("--trace", type=Path, help="write a JSONL trace of every step here")
    ap.add_argument("--mode", choices=["word", "continuation"], default="word")
    ap.add_argument("-q", "--quiet", action="store_true")
    args = ap.parse_args()
    if args.trace:
        args.trace.parent.mkdir(parents=True, exist_ok=True)
    gen = Generator(Jevos(args.url), Grammar(), verbose=not args.quiet, mode=args.mode)
    t = time.perf_counter()
    answer = gen.generate(args.question, args.max_words, args.trace)
    print(f"\nQ: {args.question}\nA: {answer}\n({time.perf_counter() - t:.1f}s)")


if __name__ == "__main__":
    main()
