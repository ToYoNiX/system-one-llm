# Experiment 4: Frame filling, quick fixes

**Date:** 2026-12-04
**Code:** `system_one_llm/frames_v2.py` (experiment 2's `frames.py` is unchanged, for comparison)
**Result:** partly better. Repeated stems are gone and some nonsense follow-up sentences are now
rejected, but others still get through. Keeping the top 3 words per blank did not change any answer.

## What changed from experiment 2

Same 14 frames and word lists as [experiment 2](02-frame-filling.md). Five changes:

1. **Stricter judge?** Tested first, not adopted (see below): no wording catches bad grammar.
2. **Repeated stems blocked.** A word cannot be used if its stem is already in the answer, in the
   frame's fixed words, or in the topic. Stems are crude suffix stripping: curve / curves / curved
   all become `curv`, shape / shaped become `shap`.
3. **Top-k words per blank** (`--beam k`). Each blank keeps its k best words from the `choice`
   probabilities (experiment 2 threw them away), the k best partial drafts go on to the next blank,
   and every sentence at the end is judged. This is the cheap version of
   [experiment 3](03-exhaustive-sentence-judging.md).
4. **Multi-word topics.** "who is bill gates?" offers `bill`, `gates` and `bill gates` for `{T}`.
5. **New stopping rule.** A follow-up sentence is chosen by a second yes/no question about the
   **last** sentence, and kept only if P(yes) ≥ 0.9 (`--keep`).

Frames were first filled in parallel (8 at once). That bought nothing (9.6 s against ~10 s one by
one, for "what is linux?") and made the output appear all at the end instead of line by line, so
the default is now one frame after another, like experiment 2 (`--workers 8` still runs them at
once). The results below were measured with 8 at once; the answers do not depend on it.

## Choosing the questions

Before coding, the candidate questions were tested on hand-written answers.

### Judge wordings: none catches grammar

| | correct, fluent? (current) | grammatical? | native speaker? | makes sense? | true, clear, well written? |
|---|---|---|---|---|---|
| Parabolic refers to a parabola in geometry. | 0.99 | 0.97 | 0.99 | 0.98 | 0.99 |
| A parabolic is a curved curve. *(bad grammar)* | 0.97 | 0.95 | 0.98 | 0.95 | 0.98 |
| Shaped parabola like means a parabolic curve symmetric. *(scrambled)* | 0.88 | 0.80 | 0.90 | 0.79 | 0.90 |
| Bill Gates is a person who founded Microsoft. *(true)* | 0.79 | 0.65 | 0.89 | 0.63 | 0.90 |
| Gates refers to a person in engineering. For example, a type is simple. | 0.88 | 0.59 | 0.84 | 0.78 | 0.87 |

The grammar wording scores the true Bill Gates answer (0.65) about the same as nonsense. Grammar has
to come from the frames (or GF), not the judge. The judge question was kept as it was.

### Stopping questions: only "the last sentence" separates anything

| | complete, nothing missing? | last sentence adds correct, relevant info? | last sentence makes sense? |
|---|---|---|---|
| …parabola in geometry. It is symmetric and curved. *(good)* | 0.97 | 0.97 | 0.99 |
| …parabola in geometry. The word is used in mathematics. *(ok)* | 0.97 | 0.98 | 0.99 |
| …parabola in geometry. Dogs are often loyal. *(off topic)* | 0.98 | **0.01** | 0.01 |
| A dog is a domestic animal. It is loyal and friendly. *(good)* | 0.73 | 0.73 | 0.71 |
| A dog is a domestic animal. It curves like a curve. *(bad)* | 0.79 | **0.24** | 0.23 |
| A dog is a domestic animal. An animal is a common type. *(bad)* | 0.70 | 0.69 | 0.76 |
| Gates refers to a person in engineering. For example, a type is simple. *(bad)* | 0.82 | 0.84 | 0.85 |

"Is anything missing?" separates nothing. "Does the last sentence add correct and relevant
information?" catches off-topic and absurd sentences, not subtle nonsense. On these 9 answers a
threshold of 0.9 kept every good parabola addition and rejected every bad one (and also the good dog
one: stopping early was preferred over adding nonsense).

## How it works

Simplified from `BeamFrameGenerator`:

```python
def fill(question, answer, frame, topics):            # beam over the blanks of one frame
    blocked = stems(answer) | stems(fixed_words(frame)) | stems(topics)
    partials = [([], 1.0)]
    for i, slot in enumerate(slots(frame)):
        new = []
        for filled, p in partials:
            words = topics if slot == "T" else [w for w in SLOTS[slot]
                                                if stem(w) not in blocked | stems(filled)]
            state = f'Question: {question}\nDraft answer: "{answer} {draft(frame, filled, mark=i)}"'
            new += [(filled + [w], p * q) for w, q in top_k(state, words, k)]   # knockout + choice
        partials = new if last_blank(i) else best(new, k)
    return [draft(frame, filled) for filled, _ in partials]

def ask(question, answer):                             # one request, two yes/no questions
    return noul(state=f'Question: {question}\nAnswer: "{answer}"',
                judge="Is the answer a correct, fluent English answer to the question?",
                last="Does the last sentence of the answer add correct and relevant information?")

# first sentence: highest judge score over all frames
cands = [(s, ask(question, s)) for f in FIRST for s in fill(question, "", f, topics)]
answer = max(cands, key=judge)

# follow-ups: highest last-sentence score, kept only above the threshold
while sentence_count(answer) < max_sentences:
    cands = [(s, ask(question, f"{answer} {s}")) for f in MORE for s in fill(question, answer, f, topics)]
    s, scores = max(cands, key=last)
    if scores["last"] < 0.9:
        break
    answer = f"{answer} {s}"
```

## Results

| Question | Experiment 2 | Experiment 4, beam 3 | Experiment 4, beam 1 |
|---|---|---|---|
| parabolic | Parabolic refers to a parabola in geometry. | Parabolic refers to a parabola in geometry. The word is used in mathematics. ~~Lines are often geometric.~~ | Parabolic refers to a parabola in geometry. The word is used in mathematics. It bends like a curve. |
| dog | Dog describes a domestic pet. | Dog describes a domestic pet. ~~An animal is a simple type. Lines are often common.~~ | Dog describes a domestic pet. ~~An animal is a common type.~~ |
| symmetric | Symmetric means similar. | Symmetric means similar. | Symmetric means similar. |
| bill gates | Gates refers to a person in engineering. ~~For example, a type is simple.~~ | Gates refers to a person in engineering. | Bill gates refers to a person in engineering. |
| time / requests | 17–27 s / 49–79 | 40–58 s / 134–203 | 19–26 s / 49–71 |

~~Struck through~~: nonsense sentences that were kept.

## What we learned

- **Stem blocking works.** "curved like a curve", "shaped like a shape" and "curved curve" no
  longer appear; the frames get a different word instead ("curved like a parabola").
- **The stopping rule helps, but 0.9 does not carry over.** It now stops correctly for symmetric
  (best addition 0.87) and Bill Gates (0.85). For dog, almost every addition scored 0.90–0.92, so
  "An animal is a simple type." got through. For parabolic, "Lines are often geometric." scored 0.97.
  The scores depend on the question: a fixed threshold picked from 9 answers was too few.
- **Top 3 per blank changed nothing.** Every first sentence was the same as with greedy filling, at
  2–3 times the cost. The judge cannot rank good answers against each other (experiment 3), so more
  candidates do not help it. The default is now `--beam 1`.
- **Multi-word topics work when chosen.** With beam 1, `{T}` picked "bill gates". With beam 3 the
  judge preferred "Gates refers to…" (0.88) over "Bill gates…" sentences. The lowercase "gates" may
  matter; not tested.

## Open problems

- Follow-up sentences: the frames in `MORE` are generic ("{NPL} are often {ADJ}."), so they invite
  nonsense, and the last-sentence score does not filter it reliably. Better frames or a threshold
  relative to the question (compared against a known off-topic sentence, for example) are options.
- Everything else from experiment 2 still holds: the answers are capped by 14 frames and ~100 words.
  That is the GF step.

## Run it

```bash
python3 -m system_one_llm.frames_v2 "what is a dog?"                 # beam 1, keep 0.9
python3 -m system_one_llm.frames_v2 "what is a dog?" --beam 3 --keep 0.95 --trace runs/dog.json
```

`--trace` writes every candidate sentence with its fill probability, judge score and last-sentence
score.
