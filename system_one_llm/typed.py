"""Experiment 5: typed frames and WordNet words.

    nix develop -c python3 -m system_one_llm.typed "what is linux?"

1. jevos classifies what the question is about (person, software, word meaning, ...); only that
   type's frames are used, so a name never gets "A bill gates is ...".
2. The noun blank is filled by walking down WordNet's noun hierarchy from the type's root: each
   step is one choice among the ~25 most common narrower words, each shown with a few words under
   it. The --branches (5) most probable first-level words are each followed straight down. Every
   word on those paths is a candidate (person -> capitalist
   -> businessperson -> entrepreneur), and the judge picks among the finished sentences, since
   jevos cannot tell when to stop.
3. Adjective blanks are a knockout over ~300 common WordNet adjectives, filled for the best nouns.
4. The best sentence by the judge wins; below --min-judge the answer is "I don't know."

WordNet supplies words and the hierarchy only, never definitions, and the topic's own entry is
never offered as an option.
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

from . import lexicon
from .frames import JUDGE, fix_articles
from .frames_v2 import stem
from .generate import chunk, question_terms
from .jevos import MAX_OPTIONS, Jevos

# type -> (description for the classifier, WordNet root for {N}, frames, capitalize the topic)
# The first frame of each type with an {N} is the one walked; the others reuse its nouns.
TYPES: dict[str, tuple[str, str, list[str], bool]] = {
    "person": ("a person, such as a scientist, artist or politician", "person.n.01",
               ["{T} is a {N}.", "{T} is a {ADJ} {N}.", "{T} is known as a {N}."], True),
    "organization": ("a company, institution or other organization", "organization.n.01",
                     ["{T} is a {N}.", "{T} is a {ADJ} {N}."], True),
    "software": ("software, a computer program or an operating system", "software.n.01",
                 ["{T} is a {N}.", "{T} is a {ADJ} {N}.", "{T} is a kind of {N}."], True),
    "place": ("a place, such as a city, country, region or building", "location.n.01",
              ["{T} is a {N}.", "{T} is a {ADJ} {N}."], True),
    "thing": ("a kind of object, animal, plant, food or substance", "physical_entity.n.01",
              ["A {T} is a {N}.", "A {T} is a {ADJ} {N}.", "A {T} is a kind of {N}."], False),
    "idea": ("an idea, activity, field of study or other abstract concept", "abstraction.n.06",
             ["{T} is a {N}.", "{T} is a kind of {N}.", "{T} is a {ADJ} {N}."], False),
    "word": ("the meaning of a describing word, such as an adjective", "entity.n.01",
             ["{T} means relating to a {N}.", "{T} means shaped like a {N}.", "{T} means {ADJ}.",
              "{T} describes something that is {ADJ}.", "{T} describes a {ADJ} {N}."], False),
}

TYPE_INSTRUCTIONS = "What is the question asking about?"
WALK_INSTRUCTIONS = (
    "Which word should replace [?] in the draft answer, so that the answer correctly answers the "
    "question? If no word fits exactly, choose the group the right word belongs to."
)
ADJ_INSTRUCTIONS = "Which word should replace [?] in the draft answer, so that the answer correctly answers the question?"


def render(frame: str, topic: str, n: str = "___", adj: str = "___") -> str:
    return fix_articles(frame.replace("{T}", topic).replace("{N}", n).replace("{ADJ}", adj))


class TypedGenerator:
    def __init__(self, jevos: Jevos, width: int = 25, branches: int = 5, max_depth: int = 14, adj_nouns: int = 2,
                 min_judge: float = 0.5, verbose: bool = True):
        self.jevos = jevos
        self.width = width          # options per step of the walk
        self.branches = branches    # first-level branches walked down
        self.examples = 3           # narrower words shown with each option of the walk
        self.max_depth = max_depth
        self.adj_nouns = adj_nouns  # adjective frames are filled for this many of the best nouns
        self.min_judge = min_judge
        self.verbose = verbose
        self.calls = 0
        self.wn = lexicon.wordnet()

    def log(self, *a) -> None:
        if self.verbose:
            print(*a, flush=True)

    def choose(self, state: str, instructions: str, options: dict[str, str | None]) -> str:
        self.calls += 1
        return self.jevos.choices(state, {"q": (instructions, options)})["q"].choice

    def classify(self, question: str) -> str:
        return self.choose(f"Question: {question}", TYPE_INSTRUCTIONS, {t: d for t, (d, *_) in TYPES.items()})

    def step(self, state: str, node, blocked: set[str]) -> list[tuple[object, float]]:
        """One level down: the narrower words of `node` with jevos's probability for each."""
        kids = lexicon.children(node, self.width, blocked)
        if len(kids) <= 1:
            return [(k, 1.0) for k in kids]
        options: dict[str, str | None] = {}
        by_key = {}
        for k in kids:
            names = lexicon.synonyms(k)
            key = names[0]
            if key in options:  # two senses with the same first word
                key = f"{names[0]} ({names[1]})" if len(names) > 1 else f"{key} ({k.name()})"
            # synonyms and a few narrower words, never the definition: "capitalist" alone does not
            # say that businesspeople are under it, "e.g. businessperson, financier" does
            examples = [lexicon.name(g) for g in lexicon.children(k, self.examples, blocked)]
            desc = ", ".join(names[1:3])
            if examples:
                desc = (desc + "; " if desc else "") + "e.g. " + ", ".join(examples)
            options[key] = desc or None
            by_key[key] = k
        self.calls += 1
        a = self.jevos.choices(state, {"q": (WALK_INSTRUCTIONS, options)})["q"]
        return [(by_key[k], p) for k, p in a.probabilities.items()]

    def walk(self, question: str, draft: str, root: str, blocked: set[str]) -> tuple[list[str], list[list[str]]]:
        """Take the `branches` most probable words one level below `root`, then go straight down
        each (the most probable narrower word at every level). Ranking whole paths by multiplied
        probabilities let one catch-all branch ("inhabitant") take every slot, so each first-level
        branch gets its own path. Returns every word visited and the paths, for the log."""
        state = f'Question: {question}\nDraft answer: "{draft}"'
        start = self.wn.synset(root)
        first = sorted(self.step(state, start, blocked), key=lambda x: -x[1])[: self.branches]
        paths: list[list] = []
        for child, _ in first:
            path = [start, child]
            for _ in range(self.max_depth - 1):
                kids = self.step(state, path[-1], blocked)
                if not kids:
                    break
                path.append(max(kids, key=lambda x: x[1])[0])
            paths.append(path)
        words: list[str] = []
        for path in paths:
            for syn in path:
                if lexicon.name(syn) not in words:
                    words.append(lexicon.name(syn))
        return words, [[lexicon.name(syn) for syn in path] for path in paths]

    def pick_adj(self, question: str, draft: str, blocked: set[str]) -> str:
        """Knockout over the common adjectives for the [?] in `draft`."""
        state = f'Question: {question}\nDraft answer: "{draft}"'
        cands = [(w, "a") for w in lexicon.adjectives() if stem(w) not in blocked]
        while len(cands) > MAX_OPTIONS:
            groups = chunk(cands, MAX_OPTIONS)
            self.calls += 1
            ans = self.jevos.choices(state, {f"g{i}": (ADJ_INSTRUCTIONS, {w: None for w, _ in g})
                                             for i, g in enumerate(groups) if len(g) > 1})
            cands = [g[0] for g in groups if len(g) == 1] + [(a.choice, "a") for a in ans.values()]
        return self.choose(state, ADJ_INSTRUCTIONS, {w: None for w, _ in cands})

    def judge(self, question: str, answer: str) -> float:
        self.calls += 1
        body = {"model": "jev-latest", "state": f'Question: {question}\nAnswer: "{answer}"',
                "questions": {"ok": {"type": "noul", "instructions": JUDGE}}}
        return self.jevos._post(body)["answers"]["ok"]["noul"]

    def generate(self, question: str, trace: Path | None = None) -> str:
        t0 = time.perf_counter()
        terms = question_terms(question) or ["it"]
        kind = self.classify(question)
        _, root, frames, is_name = TYPES[kind]
        topic = " ".join(w.capitalize() for w in terms) if is_name else " ".join(terms)
        blocked = {stem(w) for w in terms} | {w.lower() for w in [topic, "_".join(terms)]}
        self.log(f"type: {kind}   topic: {topic!r}   WordNet root: {root}")

        cands: list[dict] = []

        def add(frame: str, sentence: str) -> float:
            p = self.judge(question, sentence)
            cands.append({"frame": frame, "sentence": sentence, "judge": p})
            return p

        # 1. walk the hierarchy once, for the first frame with a noun blank
        nouns: list[str] = []
        paths: list[list[str]] = []
        noun_frames = [f for f in frames if "{N}" in f and "{ADJ}" not in f]
        if noun_frames:
            f0 = noun_frames[0]
            t = time.perf_counter()
            words, paths = self.walk(question, render(f0, topic, n="[?]"), root, blocked)
            nouns = [n for n in words if stem(n) not in blocked]
            self.log(f"walk ({len(nouns)} words, {time.perf_counter() - t:.1f}s):")
            for path in paths:
                self.log("    " + " -> ".join(path))

        # 2. every noun on the path in every noun-only frame
        ranked: dict[str, float] = {}
        for f in noun_frames:
            for n in nouns:
                p = add(f, render(f, topic, n=n))
                ranked[n] = max(ranked.get(n, 0.0), p)
            best = max((c for c in cands if c["frame"] == f), key=lambda c: c["judge"])
            self.log(f"  {best['judge']:.2f}  {best['sentence']:55} (best of {len(nouns)})")

        # 3. adjective frames, for the best nouns (or on their own)
        top_nouns = sorted(ranked, key=lambda n: -ranked[n])[: self.adj_nouns]
        for f in frames:
            if "{ADJ}" not in f:
                continue
            t = time.perf_counter()
            for n in (top_nouns if "{N}" in f else [""]):
                adj = self.pick_adj(question, render(f, topic, n=n, adj="[?]"), blocked | {stem(n)})
                add(f, render(f, topic, n=n, adj=adj))
            best = max((c for c in cands if c["frame"] == f), key=lambda c: c["judge"])
            self.log(f"  {best['judge']:.2f}  {best['sentence']:55} ({time.perf_counter() - t:.1f}s)")

        best = max(cands, key=lambda c: c["judge"])
        answer = best["sentence"] if best["judge"] >= self.min_judge else "I don't know."
        if best["judge"] < self.min_judge:
            self.log(f"best was {best['sentence']!r} at {best['judge']:.2f} < {self.min_judge}")
        if trace:
            trace.parent.mkdir(parents=True, exist_ok=True)
            trace.write_text(json.dumps({"question": question, "type": kind, "nouns": nouns, "paths": paths if noun_frames else [], "answer": answer,
                                         "candidates": sorted(cands, key=lambda c: -c["judge"]),
                                         "seconds": time.perf_counter() - t0}, indent=1))
        return answer


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("question")
    ap.add_argument("--width", type=int, default=25, help="options per step of the hierarchy walk (max 26)")
    ap.add_argument("--branches", type=int, default=5, help="first-level branches of the walk to follow down")
    ap.add_argument("--min-judge", type=float, default=0.5, help="below this, answer \"I don't know.\"")
    ap.add_argument("--url", default="http://127.0.0.1:8017")
    ap.add_argument("--trace", type=Path, help="write every candidate sentence and score here (JSON)")
    ap.add_argument("-q", "--quiet", action="store_true")
    args = ap.parse_args()
    gen = TypedGenerator(Jevos(args.url), width=min(args.width, MAX_OPTIONS), branches=args.branches, min_judge=args.min_judge,
                         verbose=not args.quiet)
    t = time.perf_counter()
    answer = gen.generate(args.question, args.trace)
    print(f"\nQ: {args.question}\nA: {answer}\n({time.perf_counter() - t:.1f}s, {gen.calls} jevos requests)")


if __name__ == "__main__":
    main()
