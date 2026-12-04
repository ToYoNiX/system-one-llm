"""Frame generation: fixed sentence frames supply the function words, jevos fills the content slots
and then judges the finished sentences.

    python -m system_one_llm.frames "what is the meaning of parabolic?"

1. Fill every frame: each {SLOT} is a choice question over that slot's words (a knockout when
   there are more than 26), with the draft shown and the current blank marked [?].
2. Score every filled frame as a whole with a yes/no question; the best one is the first sentence.
3. Fill the follow-up frames after it; keep the best only if the whole answer scores no lower,
   up to --max-sentences.
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

from .generate import chunk, question_terms
from .jevos import MAX_OPTIONS, Jevos

SLOTS: dict[str, list[str]] = {
    "N": """curve shape line path parabola graph point arc arch bowl dish mirror antenna ball object
        equation function square value number axis center side form way thing kind type
        motion light sun sky color animal pet dog cat person friend""".split(),
    "NPL": """curves shapes lines paths parabolas graphs points arcs bowls dishes mirrors antennas
        objects equations functions numbers sides things animals pets dogs cats people""".split(),
    "FIELD": "mathematics geometry physics algebra engineering astronomy biology".split(),
    "ADJ": """parabolic curved round symmetric smooth straight steep flat open upward downward
        mathematical geometric quadratic simple common similar bright blue small large high low
        loyal friendly domestic""".split(),
    "V": "curves opens bends rises falls moves looks barks lives".split(),
}

# The first sentence of an answer. {T} is the word from the question.
FIRST = [
    "{T} means {ADJ}.",
    "{T} means shaped like a {N}.",
    "{T} means {ADJ} like a {N}.",
    "{T} describes something that is shaped like a {N}.",
    "{T} describes a {ADJ} {N}.",
    "{T} refers to a {N} in {FIELD}.",
    "A {T} is a {ADJ} {N}.",
    "A {T} is a kind of {N}.",
]
# Sentences that may follow.
MORE = [
    "It is {ADJ} and {ADJ}.",
    "A {N} is a {ADJ} {N}.",
    "It {V} like a {N}.",
    "The word is used in {FIELD}.",
    "{NPL} are often {ADJ}.",
    "For example, a {N} is {ADJ}.",
]

SLOT_RE = re.compile(r"\{(\w+)\}")
FILL_INSTRUCTIONS = (
    "Which word should replace [?] in the draft answer, so that the answer correctly answers the question?"
)
JUDGE = "Is the answer a correct, fluent English answer to the question?"


def fix_articles(s: str) -> str:
    s = re.sub(r"\b([Aa]) ([aeiouAEIOU])", lambda m: m.group(1) + "n " + m.group(2), s)
    return s[:1].upper() + s[1:]


class FrameGenerator:
    def __init__(self, jevos: Jevos, verbose: bool = True):
        self.jevos = jevos
        self.verbose = verbose
        self.calls = 0

    def log(self, *a) -> None:
        if self.verbose:
            print(*a, flush=True)

    def _state(self, question: str, answer: str, draft: str) -> str:
        text = (answer + " " + draft).strip()
        return f'Question: {question}\nDraft answer: "{text}"'

    def pick(self, state: str, words: list[str]) -> tuple[str, float]:
        """Knockout choice over `words`; returns the winner and its final probability."""
        cands = [(w, "w") for w in words]
        while len(cands) > MAX_OPTIONS:
            gs = chunk(cands, MAX_OPTIONS)
            asked = {f"g{i}": g for i, g in enumerate(gs) if len(g) > 1}
            winners = [g[0] for g in gs if len(g) == 1]
            self.calls += 1
            ans = self.jevos.choices(state, {q: (FILL_INSTRUCTIONS, {w: None for w, _ in g}) for q, g in asked.items()})
            winners += [(a.choice, "w") for a in ans.values()]
            cands = winners
        if len(cands) == 1:
            return cands[0][0], 1.0
        self.calls += 1
        a = self.jevos.choices(state, {"q": (FILL_INSTRUCTIONS, {w: None for w, _ in cands})})["q"]
        return a.choice, a.probabilities[a.choice]

    def fill(self, question: str, answer: str, frame: str, terms: list[str]) -> str:
        used = set(re.findall(r"[a-z]+", answer.lower()))
        filled: list[str | None] = [None] * len(SLOT_RE.findall(frame))
        slots = SLOT_RE.findall(frame)

        def draft(mark: int | None) -> str:
            it = iter(range(len(slots)))

            def rep(m: re.Match) -> str:
                i = next(it)
                if filled[i] is not None:
                    return filled[i]
                return "[?]" if i == mark else "___"

            return fix_articles(SLOT_RE.sub(rep, frame))

        for i, slot in enumerate(slots):
            words = terms if slot == "T" else SLOTS[slot]
            # no word twice in one answer: repeats were the word-by-word loop's main failure
            words = [w for w in words if slot == "T" or (w not in used and w not in filled)]
            w, _ = self.pick(self._state(question, answer, draft(i)), words)
            filled[i] = w
        return draft(None)

    def judge(self, question: str, answer: str) -> float:
        self.calls += 1
        body = {
            "model": "jev-latest",
            "state": f'Question: {question}\nAnswer: "{answer}"',
            "questions": {"ok": {"type": "noul", "instructions": JUDGE}},
        }
        return self.jevos._post(body)["answers"]["ok"]["noul"]

    def best_sentence(self, question: str, answer: str, frames: list[str], terms: list[str]) -> tuple[str, float]:
        scored = []
        for f in frames:
            t = time.perf_counter()
            s = self.fill(question, answer, f, terms)
            full = (answer + " " + s).strip()
            p = self.judge(question, full)
            scored.append((p, s))
            self.log(f"  {p:.2f}  {s:55} ({time.perf_counter() - t:.1f}s)")
        p, s = max(scored)
        return s, p

    def generate(self, question: str, max_sentences: int = 3, trace: Path | None = None) -> str:
        terms = question_terms(question) or ["it"]
        self.log("first sentence:")
        answer, score = self.best_sentence(question, "", FIRST, terms)
        self.log(f"-> {answer!r} ({score:.2f})")
        steps = [{"answer": answer, "score": score}]
        while len(steps) < max_sentences:
            self.log("next sentence:")
            s, p = self.best_sentence(question, answer, MORE, terms)
            if p < score:
                self.log(f"-> stop: best addition {s!r} scores {p:.2f} < {score:.2f}")
                break
            answer, score = answer + " " + s, p
            steps.append({"answer": answer, "score": score})
            self.log(f"-> {answer!r} ({score:.2f})")
        if trace:
            trace.parent.mkdir(parents=True, exist_ok=True)
            trace.write_text(json.dumps({"question": question, "steps": steps}, indent=1))
        return answer


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("question")
    ap.add_argument("--max-sentences", type=int, default=3)
    ap.add_argument("--url", default="http://127.0.0.1:8017")
    ap.add_argument("--trace", type=Path)
    ap.add_argument("-q", "--quiet", action="store_true")
    args = ap.parse_args()
    gen = FrameGenerator(Jevos(args.url), verbose=not args.quiet)
    t = time.perf_counter()
    answer = gen.generate(args.question, args.max_sentences, args.trace)
    print(f"\nQ: {args.question}\nA: {answer}\n({time.perf_counter() - t:.1f}s, {gen.calls} jevos requests)")


if __name__ == "__main__":
    main()
