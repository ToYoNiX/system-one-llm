# Experiment 5: Typed frames and WordNet words

**Date:** 2026-12-04
**Code:** `system_one_llm/typed.py`, `system_one_llm/lexicon.py`, `flake.nix`
**Result:** the first real answers outside the toy vocabulary ("Linux is an operating system.",
"Paris is a city."). Now the limit is what jevos knows: it does not know who Bill Gates is.

## Why

[Experiment 4](04-frame-filling-quick-fixes.md) left two frame problems:

1. **Missing words.** ~100 hand-picked words about shapes and animals: no "operating system" for
   Linux, so the best was "Linux describes an open type." (judge 0.11).
2. **Frames that assume a word type.** "A {T} is a {ADJ} {N}." gave "A bill gates is a common
   person.": the frame only fits common nouns, but every frame was tried for every topic.

## The environment

WordNet 3.0 (Princeton's English dictionary: ~117,000 nouns, adjectives and verbs, organized in a
hierarchy from general to specific) comes from nixpkgs, read with Python's `nltk`:

```bash
nix develop        # Python 3.14 + nltk, WordNet 3.0, WORDNET_DICT pointing at its files
```

`flake.nix` must be known to git for `nix develop` to see it (`git add flake.nix`).

nltk normally compares a WordNet it reads against its own downloaded copy (only for its
multilingual features). `lexicon.py` skips that step with a small subclass, so nothing else has to
be downloaded.

## How it works

### 1. jevos classifies the question

One `choice` on the question alone, with 7 types. Each type has its own frames and its own
starting point in WordNet:

| Type | Starting point | Frames |
|---|---|---|
| person | person | {T} is a {N}. / {T} is a {ADJ} {N}. / {T} is known as a {N}. |
| organization | organization | {T} is a {N}. / {T} is a {ADJ} {N}. |
| software | software | {T} is a {N}. / {T} is a {ADJ} {N}. / {T} is a kind of {N}. |
| place | location | {T} is a {N}. / {T} is a {ADJ} {N}. |
| thing | physical entity | A {T} is a {N}. / A {T} is a {ADJ} {N}. / A {T} is a kind of {N}. |
| idea | abstraction | {T} is a {N}. / {T} is a kind of {N}. / {T} is a {ADJ} {N}. |
| word | entity | {T} means relating to a {N}. / {T} means shaped like a {N}. / {T} means {ADJ}. / ... |

For names (person, organization, software, place) the topic is capitalized: "Bill Gates", "Linux".

### 2. jevos walks down WordNet for the noun

Starting at the type's root, each step is one `choice` among the 25 most common narrower words
(ranked by how often the words under them appear in WordNet's frequency counts, then by how many
words are under them). Each option is described by synonyms and **a few of the words under it**,
never by its definition:

```
capitalist: e.g. businessperson, investor, financier
```

The 5 most probable words at the first level are each followed straight down (the most probable
narrower word at every level), until there is nothing narrower:

```
software -> operating system -> UNIX
software -> program -> interface -> command line interface
software -> database management system -> object-oriented database management system -> ...
```

**Every word on every path is a candidate**, and the judge picks among the finished sentences.
jevos is not asked when to stop going down: in experiment 1 it could not tell when an answer was
complete.

### 3. Adjectives, the judge, "I don't know"

Adjective blanks are a knockout over the 300 most common WordNet adjectives (numbers and
quantities like "two" and "many" removed), filled for the 2 best nouns. Every sentence gets the
judge question from experiment 2; the best one wins. Below 0.5 the answer is "I don't know."

The topic's own WordNet entry is never offered (`linux.n.01` sits under UNIX; it is blocked), and
WordNet's definitions are never used: WordNet supplies words, jevos supplies the meaning.

### The loop

Simplified from `TypedGenerator.generate`:

```python
kind = choice(f"Question: {question}", "What is the question asking about?", TYPES)  # person, software, ...
root, frames = TYPES[kind]

# walk once, for the type's first noun frame
draft = render(frames[0], topic, n="[?]")               # 'Linux is a [?].'
first = top(step(draft, root), 5)                       # 5 first-level branches
paths = [[root, b] for b in first]
for path in paths:
    while kids := children(path[-1], 25):               # most common 25, described by example words
        path.append(best(choice(draft, kids)))          # straight down each branch
nouns = unique(word for path in paths for word in path)

# every noun in every noun frame, judged as a whole sentence
cands = [render(f, topic, n=n) for f in noun_frames for n in nouns]
# adjective frames for the 2 best nouns
cands += [render(f, topic, n=n, adj=knockout(adjectives, draft)) for f in adj_frames for n in best_2]

best = max(cands, key=judge)
answer = best if judge(best) >= 0.5 else "I don't know."
```

## Results

| Question | Type chosen | Answer | Judge | Time |
|---|---|---|---|---|
| what is linux? | software | **Linux is an operating system.** | 0.98 | 26 s |
| what is paris? | place | **Paris is a city.** | 0.98 | 27 s |
| what is a dog? | thing | **A dog is a kind of domestic animal.** | 0.94 | 40 s |
| what is the meaning of parabolic? | idea | Parabolic is a kind of curve. | 0.98 | 36 s |
| what does symmetric mean? | idea | Symmetric is a kind of reciprocality. | 0.87 | 37 s |
| what is mathematics? | idea | Mathematics is a fundamental abstraction. | 0.85 | 35 s |
| who is albert einstein? | person | Albert Einstein is a specific person. | 0.96 | 37 s |
| who is bill gates? | person | Bill Gates is a person. | 0.53 | 40 s |

Before (experiment 4): "Linux describes an open type." and "Bill gates refers to a person in
engineering."

## What we learned

### Where it works: the walk finds the right word, the judge recognizes it

Linux: software → **operating system** in one step. Paris: location → region → geographical
area → urban area → municipality → **city**. Dog: … → living thing → organism → **animal** →
**domestic animal**. The walk often goes past the right word to odd leaves (tabby, anisogamy,
Bermudan), but the judge picks the right word from the middle of the path.

### The limit is now jevos's knowledge

The walk for Bill Gates never reached the business words, so the probe below gave the judge the
right words directly:

| Bill Gates is … | judge |
|---|---|
| a person | 0.53 |
| a politician | 0.40 |
| a founder | 0.11 |
| a billionaire | 0.10 |
| a businessman | 0.09 |
| an entrepreneur | 0.08 |
| a computer scientist | 0.08 |
| a dog | 0.01 |

jevos does not know who Bill Gates is: "politician" beats "entrepreneur" five to one. The judge
is the system's only source of knowledge, so no walk or frame can do better than this. Einstein is
similar: "a person" 0.93, but no profession word reached the top.

### The walk's first step is hard

At the first level under "person" (402 narrower words, the top 25 offered) jevos is unsure: the
best option gets 0.10–0.25. "inhabitant" ranks high for everyone (everyone lives somewhere), then
"American" for every American. Two changes helped:

- **Describing options by words under them** ("capitalist: e.g. businessperson, investor,
  financier") moved "capitalist" from #16 to #5 for Bill Gates and "entertainer" from #7 to #3
  for Taylor Swift.
- **Five separate branches instead of the 3 best paths.** Keeping the 3 best paths, ranked by
  multiplied probabilities, put all 3 inside "inhabitant" (Costa Rican, Mexican-American, ...).

### The classifier misses "word meaning"

"parabolic" and "symmetric" are adjectives, but jevos classified both questions as **idea**, so
the frames were "{T} is a kind of {N}.", which do not fit adjectives ("Parabolic is a kind of
curve."). Whether the topic is a noun, a name or an adjective is grammar, which a lexicon knows:
WordNet (or GF) could tell us the topic's word type without giving its meaning.

### Adjectives cost the most and help the least

The adjective knockout is ~20 s of each run's 26–40 s. It won twice ("fundamental abstraction",
"specific person"), each only slightly above the plain noun sentence, and produced odd phrases
("a proper UNIX", "an equal mutuality").

## Next steps

- Use the lexicon for the topic's **word type** (noun / name / adjective) to choose frames, instead
  of the classifier; keep the classifier for what kind of thing a noun or name is.
- Cut or shrink the adjective step (for example 100 adjectives, or only when the noun sentence
  scores low).
- Follow-up sentences per type (experiment 5 writes one sentence).
- Knowledge: the answers are capped by what jevos knows. Bigger frames or vocabularies do not
  change that.

## Run it

```bash
nix develop
python3 -m system_one_llm.typed "what is linux?"
python3 -m system_one_llm.typed "who is bill gates?" --branches 8 --trace runs/gates.json
```

The first run takes ~20 s longer while it computes WordNet's frequency counts; they are then
cached in `.cache/` (git ignores it).
