# Experiment 9: jevos detects, code assembles by types

**Date:** 2026-12-04
**Code:** `system_one_llm/assemble.py` (run with `compose_eval.py --method assemble`)
**Result:** better than the fixed pipeline. On a fresh set written after all tuning, 10/15
against experiment 8's 7/15. 20/22 requests that need combining and every request experiment 8's
pipeline could not express. Slower: 2.8 s median, 2 jevos requests. New weak point: a strong false
yes gets forced into the program.

## Why

[Experiment 8](08-detect-then-plan.md) showed that combining works when jevos only reports what the
request says and code plans. But its plan was one fixed pipeline
(`source → keep → change each → finish`), and 3 of its 7 combined failures were shapes the pipeline
could not express: largest minus smallest, how many times the largest appears, a text joined with
its reverse. Each new shape would have needed new hand-written rules.

Here nothing is fixed: **each detected operation brings its frames, and code searches for every
program whose types fit.** Which program wins is decided by one principle instead of rules.

## How it works

### 1. Detection: one jevos request

What the function takes and returns (two choices, kept as probabilities), and one yes/no per
**operation**, in experiment 8's "does the text say" wording:

```
Does the text of the request say largest, biggest, greatest or maximum, or a word with the same meaning?
Does the text of the request say count, how many, or the number of, or a word with the same meaning?
...                                                                  (40 operations)
```

One operation can bring several frames: "largest" is `max(list)` and `max(a, b)`, "sum" is
`sum(list)` and `a + b`, "reverse" works on lists and on text. 47 frames in all, each with typed
arguments and an English description:

```python
F("sum",     NUM,  [LIST],      "sum({0})",          "the sum of {0}"),
F("largest", NUM,  [NUM, NUM],  "max({0}, {1})",     "the larger of {0} and {1}"),
F("greater", BOOL, [NUM, K],    "({0} > {1})",       "{0} is greater than {1}"),   # K: a number from the request
F("sort_down", LIST, [LIST], "sorted({0}, reverse=True)", "...", also=["sort"]),   # explains two detections
F("", LIST, [LIST, BOOL], "[x for x in {0} if {1}]", "the items x of {0} for which {1}", binder=True),
```

Three frames are **structural**: keep items where, leave out items where, and change each item,
plus "and". They are never asked about and are used whenever the types need them.

### 2. Assembly: code builds every program that type-checks

Bottom-up, up to 5 frames. Leaves are the inputs, the numbers written in the request, and inside
item bodies the item `x`. Rules:

- each detected operation and each request number is used at most once;
- every input is used, and nothing is computed from constants alone;
- no frame directly inside itself, no argument twice (`x < x`), no `[x for x in xs]`;
- comparison bounds (`> 10`, `between 10 and 20`, `divisible by 3`) must be numbers written in the
  request. Every comparison question asks about "a number", and without this, "the difference
  **between** the largest and smallest" (between = 0.97) built `x - min(xs) < x < x`.

This is done for every likely input kind (P ≥ 0.1), and every return type is a candidate.

### 3. Scoring: how well a program explains the answers

```python
score = log P(input) + log P(return type)
      + sum(log P(yes) if op used else log P(no)  for every detected op)
      + sum(log 0.95 if used else log 0.05        for every number in the request)
      - 0.3 * frames
```

A strong yes left unused costs a lot, and a weak false yes (0.3) costs little. This is what makes
"the sum of the **even** numbers" build the filter: `sum(xs)` leaves "even" (0.99) unexplained.

### 4. Judging: one jevos request

The 8 best candidates are described in English from their frames, with brackets for nesting, and
jevos answers yes/no for each:

```
Does this function do exactly what the request asks for? The function returns
(the largest item of the input list) minus (the smallest item of the input list).
```

Final pick: score + log P(judge yes).

### The loop

Simplified from `Assembler.generate`:

```python
a = ask(request, {"input": choice(INPUTS), "returns": choice(RETURNS),
                  **{op: yes_no(q) for op, q in OPS.items()}})              # jevos, one request
allowed = {op for op in OPS if a[op] >= 0.2}

cands = []
for inp in likely_inputs(a["input"]):
    frames = [f for f in FRAMES if f.structural or f.op in allowed]
    cands += [(inp, t) for t in build_bottom_up(inputs[inp], numbers, frames, max_frames=5)
              if t.uses_all_inputs]                                          # code

best  = sorted(cands, key=score)[:8]                                        # code
judge = ask(request, {i: yes_no(f"... The function returns {t.desc}.") for i, t in best})  # jevos
return max(best, key=lambda c: score(c) + log(judge[c]))
```

## Results

| | Exp 7 | Exp 8 (fixed pipeline) | **Exp 9 (by types)** |
|---|---|---|---|
| Combined (22) | 2 | 15 | **20** |
| Basic (14) | 9 | 11 + 1 lucky | **13 + 1 lucky** |
| Held-out (10) | 2 | 7 + 1 lucky | **10**, but tuned on, see below |
| **Fresh (15)**, written after all tuning, run once | not run | 7 + 1 lucky | **10** |
| jevos requests | 4–34 | 1–2 | 2 |
| Median / slowest | 1.9 s / 17 s | 1.5 s / 2.0 s | 2.8 s / 3.1 s |

**The held-out set is not held out for this experiment.** Failures on it led to two changes: the
"count" wording and the range/square fixes. That is why the **fresh set** exists. It was written
after the last change, deliberately includes things no frame can build (cube, average of two
numbers, subtract the smallest from each item), and was run once with experiments 8 and 9 with
no changes after. It is the fair comparison: **10/15 against 7/15.**

Lucky passes are counted as failures above. Experiment 8's lucky pass on the fresh set: "check whether
a list contains the number 7" → `len([x for x in xs if x >= 7])`, which returns 1, and Python treats
`1 == True` as true. In experiment 9 there is one: "square every number in a
list" → `sorted([(x ** 2) for x in xs])` (an order nobody asked for, after a false yes for "sort").
Two passes are correct but redundant: `sorted(xs[::-1], reverse=True)` and
`[x for x in list(range(1, n + 1)) if (x >= 1)]`.

The shapes experiment 8 could not express, now found by the search:

```python
(max(xs) - min(xs))                     # the difference between the largest and smallest
xs.count(max(xs))                       # how many times the largest number appears
(s + s[::-1])                           # join a text with its reverse
((a + b) ** 2)                          # the square of the sum of two numbers
(len(xs) > 3)                           # a list has more than 3 items (experiment 8: any(x > 3 ...))
abs((b - a))                            # the absolute difference between two numbers (fresh)
all((x % 2 == 0) for x in xs)           # every number in a list is even (fresh)
max([x for x in xs if not (x >= 50)])   # the largest number less than 50 (fresh)
```

### Development steps (combined / basic / held-out)

| Step | Combined | Basic | Held-out |
|---|---|---|---|
| First version | one request tried: `max([x for x in xs if ((x - min(xs)) < x < x)])` | | |
| Bounds must be request numbers; no argument twice | 17 | 11 | 8 |
| Input and return type soft; keep and drop filters instead of a "remove" operation; frames that explain several detections; brackets in descriptions; no identity maps; "count" and "sort" wording; retry with weaker detections if nothing fits | 18 | 13 | 9 |
| "product" without "times"; "negate" wording; "how many times" explains "count"; range from a request number | 20 | 14 | 9 |
| Fix (my bug): duplicate removal ignored which numbers a program used, so the range change did nothing | 20 | 14 | 9 |
| Squaring explains "power". First try (my bug) removed the square frame whenever "power" was not detected: 20 / 12 / 10; fixed | 20 | 14 | 10 |

### Where the time goes

| | Detection (40 yes/no + 2 choices) | Judge (8 yes/no) | Assembly (code) |
|---|---|---|---|
| "return the sum of the even numbers in a list" | 2.61 s | 0.30 s | < 0.01 s |
| "return the squares of the numbers from 1 to n" | 2.75 s | 0.49 s | < 0.01 s |

About 60 ms per question. Searching every program is free compared with asking jevos. Experiment 8
was faster only because it asked fewer questions (21).

## What still fails

| Kind | Requests | Why |
|---|---|---|
| **Strong false yes forced in** | contains the number 7 → `(any((x >= 7) ...) and (len(xs) in xs))`; how many are between 1 and 9 → `any((len(list(range(9, x + 1))) >= 1) ...)` | "count" 0.88 and "at least" 0.81 for "contains the number 7"; "the numbers from 1 to n" 0.88 for "between 1 and 9". The score punishes leaving them out, and free assembly always finds *some* place to put them. In experiment 8 a false yes with no place in the pipeline was simply ignored. |
| **Scope** | the largest absolute value → `abs(max(xs))`; sum the squares → `(sum(xs) ** 2)` | Both orders explain the same detections. The judge cannot separate them (0.94 vs 0.91 for "the absolute value of (the largest item)" vs "the largest item of (the absolute values)"), so the smaller program wins. |
| **No frame for it** | cube; the average of two numbers; subtract the smallest from every item | No cube frame, average only of lists, and lists are not allowed inside item bodies. |

## What we learned

- **Types plus one scoring principle beat hand-written planning.** The fixed pipeline's rules
  ("conditions filter a list", "numbers by confidence", "an order only when asked") became one
  score: explain the yeses, use the numbers, stay small. Shapes nobody wrote down are found by
  the search.
- **"Explain every yes" works both ways.** It is what makes combining work (`sum(xs)` leaves "even"
  unexplained), and also what turns a confident false yes into junk. Jevos's lean toward yes was
  harmless in experiment 8 and costly here.
- **Jevos can tell that a request removes something, not what.** Asked "does the request say to
  remove the odd numbers?" for "keep only the numbers greater than 10", it said yes (0.97), and yes
  for negative, even and larger numbers too. So "remove" is no longer asked about; keeping and
  leaving out are both structural, and the judge picks. It rated the right program 0.96 and the
  inverted one 0.39.
- **The judge rejects wrong programs but cannot read scope.** Brackets in the descriptions fixed
  `(a + b) ** 2` vs `(a ** 2) + b`, where every candidate had been rated 0.20. They did not fix
  `abs(max)` vs `max(abs)`.
- **Some detections imply others.** Sorting in reverse is sorting, squaring is raising to a power,
  "how many times" says "how many". A frame now lists every detection it explains, and that
  general rule replaced fixes for single requests.
- **Speed is the number of questions.** Assembly costs nothing; every yes/no question costs ~60 ms.
- **A test set stops being held out once its failures lead to changes.** Two of this experiment's
  fixes came from held-out failures, so its 10/10 says little. The honest number came from a fresh
  set written after the last change and run once. From now on: write the next set before looking at
  any results on it, and do not change anything because of it.

## Next steps

- **Make a false yes cheaper to ignore.** For example, when the best program that leaves a yes
  unexplained is much smaller, ask jevos a follow-up about just that word ("In this request, does
  'between' compare a value with two bounds?"), or give the judge more weight and more candidates.
- **Questions from the differences between candidates.** When the top candidates differ only in
  scope, ask about that difference: "Is each item squared before the items are added up?". That is a
  fact stated in the text, which jevos is good at, instead of comparing two long descriptions.
- **Fewer detection questions.** Ask only the operations that fit the likely input type, or group
  operations, to bring it back under 2 s.
- More frames: power with a fixed exponent (cube), averages of two numbers, lists inside item bodies.

## Run it

```bash
python3 -m system_one_llm.assemble "return the difference between the largest and smallest numbers in a list"
python3 -m system_one_llm.compose_eval --method assemble                 # combined set
python3 -m system_one_llm.compose_eval --method assemble --set fresh -v  # with detections and ranking
```

`-v` prints the detections, the candidates' scores and the judge's answers. Standard library only.
