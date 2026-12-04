# Experiment 1: Word-by-word generation

**Date:** 2026-12-04
**Code:** `system_one_llm/generate.py`, `system_one_llm/grammar.py`
**Result:** failed. The output is a pile of words about the topic, not sentences.

## The idea

Run jevos the way an LLM generates text: one word at a time. An LLM scores its whole vocabulary
and picks the next token; here a grammar lists the words that may come next, and jevos picks one
of them. The chosen word is added to the answer, and the loop runs again with the longer answer,
until jevos picks `STOP`.

```
Question: what is the meaning of parabolic?
Answer so far: ""            -> jevos picks "it"
Answer so far: "It"          -> jevos picks "means"
Answer so far: "It means"    -> ...                  -> STOP
```

## How it worked

### The grammar

Instead of GF, a small hand-written English grammar (`grammar.py`): an Earley parser over about
20 rules (sentence, noun phrase, verb phrase, prepositional phrase…) and a vocabulary of about 250
words in categories (noun, adjective, verb, preposition…). Content words from the question
("parabolic") are added as their own category. Given the words so far, it returns every word that
can come next, and whether the answer may end there.

```python
g = Grammar().with_terms(["parabolic"])
groups, can_stop = g.next_options(["parabolic", "means"])
# groups = {"DET": ["a", "an", "the", ...], "ADJ": [...29 words], "N": [...71 words],
#           "P": [...], "literal": [".", ","], ...}      can_stop = False
```

After "parabolic means", about 150 words are allowed.

### Picking a word: a knockout

jevos takes at most 26 options, so each word is picked in rounds. The candidates are packed into
groups of at most 26 (keeping each category together where possible), and one request asks a
`choice` for every group. The group winners, plus `.`, `,` and `STOP` (when allowed), go into a
final `choice`.

### The loop

Simplified from `Generator.generate` and `Generator.pick`:

```python
words = []
for _ in range(max_words):
    state = f'Question: {question}\nAnswer so far: "{render(words)}"'
    cands, specials = grammar_next_words(words)       # ~150 words; "STOP" if the answer may end

    while len(cands) + len(specials) > 26:            # knockout rounds
        groups = chunk(cands, 26)
        answers = jevos.choices(state, {               # one request, one choice per group
            f"g{i}": (INSTRUCTIONS, {w: None for w in g}) for i, g in enumerate(groups)
        })
        cands = [a.choice for a in answers.values()]  # the winners

    final = jevos.choices(state, {"final": (FINAL_INSTRUCTIONS, cands + specials)})["final"]
    if final.choice == "STOP":
        break
    words.append(final.choice)                        # the answer grows; the next state includes it
```

The instructions were: *"Which option is the best next word for the answer so far, so that the
finished answer correctly answers the question?"*, plus *"Choose STOP only if the answer so far is
already complete."* in the final round.

### Two variants

- **word** (default): options are bare words, `{"curves": None, "means": None, ...}`.
- **continuation** (`--mode continuation`): each option carries the answer it would make, e.g.
  `"means": 'the answer continues as "Parabolic means ..."'`, so the model judges a sentence
  instead of a lone word.

## Results

"what is the meaning of parabolic?"

| Variant | Output | Time |
|---|---|---|
| word | *Parabola curves parabolas. Curved curved curves curves curves. Curves curves curves. Curved curved curved curves curves curves. Curves curves curves.* | 52 s, 25 words |
| continuation | *Parabolas curves curve. Curve curves curved curves, or curved geometry curves geometry,* | 175 s, 15 words |

Each word took 0.4 to 3.6 s (word variant). jevos never chose `STOP` in these runs; the word limit
ended them. In a later run by hand it did stop, but after the same kind of repeated words.

## Why it failed

### 1. jevos judges meaning well, but not word order

Probe: a yes/no question on whole answers, *"Is the answer a correct, fluent English answer to the
question?"*

| Answer | P(yes) |
|---|---|
| Parabolic means shaped like a parabola, a symmetric curve. | 0.96 |
| It describes a curve that is shaped like a parabola. | 0.98 |
| Parabolic means a small friendly animal that barks. | 0.01 |
| Parabola curves parabolas. Curved curved curves curves curves. | 0.29 |
| Shaped parabola like means a parabolic curve symmetric. *(scrambled)* | 0.88 |
| Parabolic means shaped *(unfinished, fine)* | 0.95 |
| Parabolic curves curve *(unfinished, bad)* | 0.95 |
| It describes a *(unfinished, fine)* | 0.03 |

Right against wrong meaning is clear (0.96 against 0.01). A scrambled sentence still gets 0.88,
and unfinished answers get unreliable scores.

### 2. The answer so far barely changes the pick

Probe: the same 5 options, with different answers so far.

| Answer so far | parabola | curves | curved | means | the |
|---|---|---|---|---|---|
| *(empty)* | 0.72 | 0.14 | 0.10 | 0.02 | 0.01 |
| "Parabolic" | 0.59 | 0.17 | 0.17 | **0.04** | 0.03 |
| "Parabolic means shaped like a" | 0.44 | 0.24 | 0.22 | 0.07 | 0.03 |
| "Curves curves curves curves" | 0.92 | 0.01 | 0.04 | 0.02 | 0.01 |

After "Parabolic" the right next word is "means", and it got 0.04. "parabola" wins every time.

### 3. The cause: jevos answers "which label fits this text?"

A `choice` is one yes/no question per option. jevos was trained to classify texts, so it treats
each word as a label for the question: "parabola" and "curves" are good labels for a question about
"parabolic"; "means", "the", "is" and "a" are never good labels. So the words that hold a sentence
together almost never win while any topic word is allowed. They only came out when the grammar
allowed nothing else (that is how "or" got picked in the continuation run).

Repeats follow from the same thing: once the answer is full of "curves", the text is even more
about curves, and "curves" stays the best label.

### 4. STOP is not a real "the answer is complete" judgment

Probe: options STOP / curves / and.

| Answer so far | STOP | curves | and |
|---|---|---|---|
| Parabolic means shaped like a parabola. *(complete, good)* | 0.29 | **0.42** | 0.29 |
| Curves curves curves. | 0.08 | 0.80 | 0.12 |
| It | 0.12 | 0.70 | 0.18 |

Even after a perfect answer, "curves" beats STOP.

### Would fewer options help?

Not with the failure itself. Each option is judged on its own, so fewer options do not change how
each one is judged: a function word still loses to any topic word in the same list. It would only
be faster.

## What we took from it

Split the work by what each part is good at:

- The **grammar** supplies the words that hold a sentence together ("means", "is", "a", "like").
  They should never be options for jevos.
- **jevos** fills only the slots that carry meaning (nouns, adjectives, phrases).
- **jevos** judges **whole** sentences with a yes/no question, where it was strong.

That became [experiment 2](02-frame-filling.md).
