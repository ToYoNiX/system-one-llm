# Experiment 3: Judging every combination

**Date:** 2026-12-04
**Code:** a one-off measurement, not in the package (the snippet below is the whole of it)
**Result:** slower than frame filling by a wide margin, and no better answer.

## The idea

In [experiment 2](02-frame-filling.md), jevos fills each blank with a `choice`, then a yes/no judge
scores the finished sentence. The judge on whole sentences was the most reliable signal so far. So:
skip the per-blank choices, build **every** sentence a frame can make from the word lists, and ask
the judge about each one. The expectation was that this might even cost less, since a `choice` is
already one yes/no question per option inside jevos.

## How it worked

One frame, `{T} refers to a {N} in {FIELD}.`, for "who is bill gates?": 39 nouns × 7 fields = 273
sentences. Each sentence is a yes/no question; they all go in one request about the same state,
so the state is read once.

```python
sents = [f"Gates refers to a {n} in {f}." for n, f in itertools.product(SLOTS["N"], SLOTS["FIELD"])]

for n in [1, 26, 100, len(sents)]:
    questions = {
        f"s{i}": {"type": "noul",
                  "instructions": f'Is "{s}" a correct, fluent English answer to the question?'}
        for i, s in enumerate(sents[:n])
    }
    answers, seconds = post({"model": "jev-latest",
                             "state": "Question: who is bill gates?",
                             "questions": questions})

# for comparison, the way experiment 2 fills one blank:
post({"model": "jev-latest",
      "state": 'Question: who is bill gates?\nDraft answer: "Gates refers to a [?] in ___."',
      "questions": {"q": {"type": "choice", "instructions": "Which word should replace [?]?",
                          "criteria": {w: None for w in SLOTS["N"][:26]}}}})
```

## Results

| | Time | Per option |
|---|---|---|
| One `choice` over 26 nouns (experiment 2's way) | 0.47 s | ~18 ms |
| 1 sentence yes/no | 0.11 s | 106 ms |
| 26 sentence yes/no, one request | 0.90 s | ~35 ms |
| 100 sentence yes/no, one request | 3.97 s | ~40 ms |
| 273 sentence yes/no, one request | 11.25 s | ~41 ms |

A sentence check costs about twice as much as one option of a `choice`: each check carries its
own sentence to read, while choice options are single words.

The best 5 of all 273:

```
0.914  Gates refers to a type in engineering.
0.913  Gates refers to a person in engineering.
0.904  Gates refers to a function in engineering.
0.881  Gates refers to a thing in engineering.
0.861  Gates refers to a object in engineering.
```

## Why it does not pay off

- **Combinations multiply; choices add.** Filling blanks one after another costs 39 + 7 options
  for this frame (about 1.5 s). Checking every combination costs 39 × 7 = 273 checks (11 s). A frame
  with an adjective and a noun is 26 × 39 = 1,014 checks. All 8 opening frames together are about
  3,460 checks, roughly 2.4 minutes for the first sentence, against ~18 s in experiment 2. With a GF
  dictionary of thousands of words, it is millions of checks per frame.
- **The judge cannot rank near-ties.** "type" (0.914) and "person" (0.913) are a tie; the judge is
  good at rejecting nonsense, not at ranking answers that are all roughly right. Checking every
  combination picks among ties at a much higher cost.

## What we took from it

The middle ground: keep experiment 2's per-blank `choice`, but keep the **top 3 words** per blank
instead of one (their probabilities are already in the response), and judge only the sentences made
from those (9 for a two-blank frame). The judge still has the final say and can fix greedy picks,
and the number of checks stays small as the vocabulary grows.
