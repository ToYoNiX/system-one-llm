# Experiment 2: Frame filling

**Date:** 2026-12-04
**Code:** `system_one_llm/frames.py`
**Result:** works for one sentence. Answers are on topic and grammatical, but only as good as the
hand-written frames and word lists allow.

## The idea

Take sentence structure away from jevos ([experiment 1](01-word-by-word-generation.md) showed it
cannot do word order). Fixed sentence **frames** supply the function words; jevos only fills the
blanks that carry meaning, then judges each finished sentence as a whole.

```
{T} refers to a {N} in {FIELD}.      ->  Parabolic refers to a parabola in geometry.
```

## How it worked

### Frames and slots

8 frames for the first sentence and 6 for follow-up sentences, written by hand:

```python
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
MORE = [
    "It is {ADJ} and {ADJ}.",
    "A {N} is a {ADJ} {N}.",
    "It {V} like a {N}.",
    "The word is used in {FIELD}.",
    "{NPL} are often {ADJ}.",
    "For example, a {N} is {ADJ}.",
]
```

Each slot has a word list: `N` (39 singular nouns), `NPL` (23 plural nouns), `ADJ` (26 adjectives),
`FIELD` (7 subjects such as geometry or biology), `V` (9 verbs). `{T}` is the topic word, taken from
the question by dropping common question words ("who is bill gates?" gives `bill`, `gates`). "a"
becomes "an" before a vowel.

### The steps

1. **Fill every frame, blank by blank, left to right.** Each blank is a `choice` over that slot's
   words (a knockout as in experiment 1 if there are more than 26). jevos sees the draft with the
   current blank marked `[?]` and the later ones as `___`:
   ```
   Question: who is bill gates?
   Draft answer: "Gates refers to a [?] in ___."
   ```
   Instruction: *"Which word should replace [?] in the draft answer, so that the answer correctly
   answers the question?"* The top word is taken and never revisited. Words already in the answer
   are removed from the options (repeats were experiment 1's main failure). The probabilities of
   the other words are thrown away.
2. **Judge each finished sentence.** One yes/no question per filled frame: *"Is the answer a
   correct, fluent English answer to the question?"* The frame with the highest P(yes) gives the
   first sentence.
3. **Follow-up sentences.** The same with the `MORE` frames, with the answer so far in the draft.
   The judge scores the **whole** answer (first sentence plus the new one). The best addition is
   kept if the whole answer scores at least as well as before; otherwise generation stops. At
   most 3 sentences.

### The loop

Simplified from `FrameGenerator`:

```python
def fill(question, answer, frame):
    filled = []
    for i, slot in enumerate(slots(frame)):
        options = topic_words if slot == "T" else [w for w in SLOTS[slot] if w not in used]
        state = f'Question: {question}\nDraft answer: "{answer} {draft(frame, filled, mark=i)}"'
        filled.append(knockout_choice(state, options))   # one or more choice requests
    return draft(frame, filled)

def best_sentence(question, answer, frames):
    scored = []
    for frame in frames:
        sentence = fill(question, answer, frame)
        p = judge(question, f"{answer} {sentence}")      # one yes/no request on the whole answer
        scored.append((p, sentence))
    return max(scored)                                   # highest P(yes)

answer, score = best_sentence(question, "", FIRST)
while sentence_count(answer) < max_sentences:
    sentence, p = best_sentence(question, answer, MORE)
    if p < score:                                        # the addition made the answer worse
        break
    answer, score = f"{answer} {sentence}", p
```

Jobs, in short: **frames** give the sentence structure, **jevos choosing** fills the words,
**jevos judging** picks the best whole sentence.

## Results

| Question | Answer | Judge | Time | Requests |
|---|---|---|---|---|
| what is the meaning of parabolic? | Parabolic refers to a parabola in geometry. | 0.99 | 18.7 s | 49 |
| what is a dog? | Dog describes a domestic pet. | 0.96 | 17.7 s | 49 |
| what does symmetric mean? | Symmetric means similar. | 0.93 | 17.5 s | 49 |
| who is bill gates? | Gates refers to a person in engineering. For example, a type is simple. | 0.88 | 27.2 s | 79 |

Experiment 1 took 52 s to produce word salad for the first question.

All filled frames for "what is the meaning of parabolic?", with the judge's score:

```
0.96  Parabolic means curved.
0.95  Parabolic means shaped like a parabola.
0.96  Parabolic means curved like a curve.
0.98  Parabolic describes something that is shaped like a curve.
0.98  Parabolic describes a curved curve.
0.99  Parabolic refers to a parabola in geometry.        <- chosen
0.97  A parabolic is a curved curve.
0.85  A parabolic is a kind of parabola.
```

## What worked

- **Filling blanks suits jevos.** It picks on-topic words: "domestic pet", "parabola in
  geometry", "person" for Bill Gates.
- **The whole-sentence judge throws out nonsense.** "Dog means shaped like a shape" 0.02,
  "A dog is a kind of kind" 0.11, "Symmetric refers to a mirror in geometry" 0.04, "Gates means
  simple" 0.02.

## Problems

1. **Capped by the frames and word lists.** "Symmetric means similar" is the best that 8 frames
   and ~100 words allow; a good answer needs "balanced", "halves" or "mirror image". "engineering"
   came up for Bill Gates because the field list has nothing like "technology" or "business".
2. **The judge's scores bunch up near the top.** "Parabolic describes a curved curve" 0.98 against
   the winner's 0.99. It does not rank good answers against each other, and does not punish bad
   grammar ("A parabolic is a curved curve" 0.97).
3. **The stopping rule is weak.** The judge mostly looks at the first sentence. For "dog", the best
   addition tied and was dropped; for Bill Gates, the nonsense "For example, a type is simple." tied
   at 0.88 and was kept, because ties are kept.
4. **Repeated word stems slip through.** "curved like a curve": only exact repeats are blocked.
5. **Names of several words.** `{T}` is one word, so "Bill Gates" became "Gates".
6. **Greedy filling.** Each blank takes its top word, chosen without seeing the words that come
   later, and is never revisited.

## Next steps

- Keep the **top 3 words** per blank instead of only the best one, and judge the sentences made
  from them (3 × 3 = 9 for a two-blank frame, about 0.4 s more). This fixes problem 6 without the
  cost of [experiment 3](03-exhaustive-sentence-judging.md).
- **Generate the frames and word lists with GF** instead of writing them by hand (problem 1).
  Large word lists will need related words grouped for the knockout.
- A better stopping rule, such as a separate "is anything important missing?" question
  (problem 3).
