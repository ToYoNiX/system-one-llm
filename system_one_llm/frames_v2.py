"""Frame filling with the quick fixes (experiment 4).

    python -m system_one_llm.frames_v2 "what is the meaning of parabolic?"

Same frames and word lists as frames.py (experiment 2), with:
1. Top-k per blank (--beam, default 1 = off): each blank keeps its k best words, and every sentence
   the beam ends with is judged. With k=3 no first sentence changed and it cost 2-3x, so it is off.
2. Stems: no word whose stem is already in the answer, the frame's fixed words or the topic
   ("curved like a curve", "shaped like a shape", "a dog is a domestic dog").
3. Multi-word topics: "who is bill gates?" offers "bill gates" for {T}, not only "bill" and "gates".
4. Stopping: a follow-up sentence is kept only if jevos says the last sentence adds correct and
   relevant information with P >= --keep (0.9).
5. --workers N fills N frames at once (default 1, one after another like frames.py). Measured: 8 at
   once took 9.6 s against ~10 s one by one, so it does not pay, and lines only print at the end.
"""
from __future__ import annotations

import argparse
import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .frames import FILL_INSTRUCTIONS, FIRST, JUDGE, MORE, SLOT_RE, SLOTS, fix_articles
from .generate import chunk, question_terms
from .jevos import MAX_OPTIONS, Jevos

LAST = "Does the last sentence of the answer add correct and relevant information?"
SUFFIXES = ("ing", "ed", "es", "s", "d", "e")


def stem(word: str) -> str:
    """Crude suffix stripping, enough for curve/curves/curved and shape/shaped/shapes."""
    w = word.lower()
    for suf in SUFFIXES:
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            return w[: -len(suf)]
    return w


def stems(text: str) -> set[str]:
    return {stem(w) for w in re.findall(r"[a-z]+", text.lower())}


def topic_options(question: str) -> list[str]:
    terms = question_terms(question) or ["it"]
    return terms + ([" ".join(terms)] if len(terms) > 1 else [])


def render_draft(frame: str, filled: list[str], mark: int | None = None) -> str:
    """The frame with the filled words in, [?] at blank `mark` and ___ at the other empty blanks."""
    it = iter(range(len(SLOT_RE.findall(frame))))

    def rep(_: re.Match) -> str:
        i = next(it)
        if i < len(filled):
            return filled[i]
        return "[?]" if i == mark else "___"

    return fix_articles(SLOT_RE.sub(rep, frame))


class BeamFrameGenerator:
    def __init__(self, jevos: Jevos, beam: int = 1, keep: float = 0.9, verbose: bool = True, workers: int = 1):
        self.jevos = jevos
        self.beam = beam
        self.keep = keep
        self.verbose = verbose
        self.pool = ThreadPoolExecutor(workers)
        self.calls = 0
        self._lock = threading.Lock()

    def log(self, *a) -> None:
        if self.verbose:
            print(*a, flush=True)

    def _count(self) -> None:
        with self._lock:
            self.calls += 1

    def top(self, state: str, words: list[str]) -> list[tuple[str, float]]:
        """The `beam` most probable words: knockout rounds down to 26, then one final choice."""
        if len(words) <= 1:
            return [(w, 1.0) for w in words]
        cands = [(w, "w") for w in words]
        while len(cands) > MAX_OPTIONS:
            gs = chunk(cands, MAX_OPTIONS)
            asked = {f"g{i}": g for i, g in enumerate(gs) if len(g) > 1}
            winners = [g[0] for g in gs if len(g) == 1]
            self._count()
            ans = self.jevos.choices(state, {q: (FILL_INSTRUCTIONS, {w: None for w, _ in g}) for q, g in asked.items()})
            winners += [(a.choice, "w") for a in ans.values()]
            cands = winners
        self._count()
        a = self.jevos.choices(state, {"q": (FILL_INSTRUCTIONS, {w: None for w, _ in cands})})["q"]
        return sorted(a.probabilities.items(), key=lambda kv: -kv[1])[: self.beam]

    def fill(self, question: str, answer: str, frame: str, topics: list[str]) -> list[tuple[str, float]]:
        """Beam over the blanks of one frame; returns the finished sentences with their fill probability."""
        slots = SLOT_RE.findall(frame)
        blocked = stems(answer) | stems(SLOT_RE.sub(" ", frame)) | {s for t in topics for s in stems(t)}
        partials: list[tuple[list[str], float]] = [([], 1.0)]
        for i, slot in enumerate(slots):
            new: list[tuple[list[str], float]] = []
            for filled, p in partials:
                if slot == "T":
                    words = topics
                else:
                    used = blocked | {s for f in filled for s in stems(f)}
                    words = [w for w in SLOTS[slot] if stem(w) not in used]
                draft = render_draft(frame, filled, mark=i)
                state = f'Question: {question}\nDraft answer: "{(answer + " " + draft).strip()}"'
                new += [(filled + [w], p * q) for w, q in self.top(state, words)]
            new.sort(key=lambda x: -x[1])
            # keep `beam` partial drafts between blanks; after the last blank keep them all for the judge
            partials = new if i == len(slots) - 1 else new[: self.beam]
        seen: dict[str, float] = {}
        for filled, p in partials:
            seen.setdefault(render_draft(frame, filled), p)
        return list(seen.items())

    def ask(self, question: str, answer: str) -> dict[str, float]:
        """The judge and the last-sentence question about one answer, in one request."""
        self._count()
        body = {
            "model": "jev-latest",
            "state": f'Question: {question}\nAnswer: "{answer}"',
            "questions": {"judge": {"type": "noul", "instructions": JUDGE},
                          "last": {"type": "noul", "instructions": LAST}},
        }
        return {k: v["noul"] for k, v in self.jevos._post(body)["answers"].items()}

    def candidates(self, question: str, answer: str, frames: list[str], topics: list[str]) -> list[dict]:
        """Fill every frame (in parallel) and score every sentence the beams end with."""

        def one(frame: str) -> tuple[list[dict], float]:
            t = time.perf_counter()
            out = []
            for sentence, fill_p in self.fill(question, answer, frame, topics):
                full = (answer + " " + sentence).strip()
                out.append({"frame": frame, "sentence": sentence, "fill": fill_p, **self.ask(question, full)})
            return out, time.perf_counter() - t

        # pool.map yields in frame order as soon as each frame (and the ones before it) is done,
        # so lines print while later frames are still being filled
        key = "last" if answer else "judge"
        per_frame = []
        for cands, seconds in self.pool.map(one, frames):
            per_frame.append(cands)
            if not cands:
                continue
            best = max(cands, key=lambda c: c[key])
            more = f", best of {len(cands)}" if len(cands) > 1 else ""
            self.log(f"  {best[key]:.2f}  {best['sentence']:55} ({seconds:.1f}s{more})")
        return [c for cands in per_frame for c in cands]

    def generate(self, question: str, max_sentences: int = 3, trace: Path | None = None) -> str:
        topics = topic_options(question)
        log: dict = {"question": question, "beam": self.beam, "keep": self.keep, "sentences": []}
        self.log("first sentence (judge):")
        cands = self.candidates(question, "", FIRST, topics)
        first = max(cands, key=lambda c: c["judge"])
        answer = first["sentence"]
        log["sentences"].append({"chosen": first, "candidates": cands})
        self.log(f"-> {answer!r} (judge {first['judge']:.2f})")
        while len(log["sentences"]) < max_sentences:
            self.log("next sentence (does the last sentence add correct, relevant information?):")
            cands = self.candidates(question, answer, MORE, topics)
            best = max(cands, key=lambda c: c["last"])
            log["sentences"].append({"chosen": best if best["last"] >= self.keep else None, "candidates": cands})
            if best["last"] < self.keep:
                self.log(f"-> stop: best addition {best['sentence']!r} scores {best['last']:.2f} < {self.keep}")
                break
            answer = answer + " " + best["sentence"]
            self.log(f"-> {answer!r} (last {best['last']:.2f}, judge {best['judge']:.2f})")
        if trace:
            trace.parent.mkdir(parents=True, exist_ok=True)
            trace.write_text(json.dumps(log, indent=1))
        return answer


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("question")
    ap.add_argument("--beam", type=int, default=1, help="words kept per blank (1 = greedy, like experiment 2)")
    ap.add_argument("--keep", type=float, default=0.9, help="last-sentence score needed to keep a follow-up sentence")
    ap.add_argument("--max-sentences", type=int, default=3)
    ap.add_argument("--workers", type=int, default=1, help="frames filled at the same time")
    ap.add_argument("--url", default="http://127.0.0.1:8017")
    ap.add_argument("--trace", type=Path, help="write every candidate and score here (JSON)")
    ap.add_argument("-q", "--quiet", action="store_true")
    args = ap.parse_args()
    gen = BeamFrameGenerator(Jevos(args.url), beam=args.beam, keep=args.keep, verbose=not args.quiet,
                             workers=args.workers)
    t = time.perf_counter()
    answer = gen.generate(args.question, args.max_sentences, args.trace)
    print(f"\nQ: {args.question}\nA: {answer}\n({time.perf_counter() - t:.1f}s, {gen.calls} jevos requests)")


if __name__ == "__main__":
    main()
