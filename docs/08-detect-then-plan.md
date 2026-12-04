# Experiment 8: jevos detects, code plans

**Date:** 2026-12-04
**Code:** `system_one_llm/plan.py` (run with `compose_eval.py --method plan`)
**Result:** combining works when the code does the planning. On experiment 7's test sets:
15/22 requests that need combining (7 → 68%), 11/14 basic, 7/10 held-out (counting lucky passes as
failures), in 1–2 jevos requests and a median of 1.5 s.

## Why

Reading jevos's source showed what experiments 1–7 kept running into
([how jevos works](#how-jevos-works-in-short)): it answers one yes/no question per pass, about a
text, and nothing else. A `choice` is one yes/no per option ("is it this one?"), each judged against
the text on its own. It cannot plan, and nothing carries over between calls.

[Experiment 7](07-frame-by-frame.md) asked it to plan anyway: pick the next frame for each blank.
It picked options that fit the whole request ("the input list xs" for "the list whose items are
added up") and lost the parts that still needed handling ("even"). So here jevos only **reports what
the request says**, and our code does the planning.

## How it works

### Round 1, one request: detection

Two `choice` questions and 19 yes/no questions about the same request, read once:

```
choice: What does the requested function take?  two numbers | one number | a list | a list and a number | a text
choice: What should it return?                   a number | True or False | a list of numbers | a text
yes/no: keep only some items? / remove items (rather than keep)? / change every item? /
        the numbers from 1 to n? / turn the number into another (square, double, ...)? /
        sort or reverse the list? / reverse the text? / capital letters? / small letters?
yes/no, one per condition: even, odd, positive, negative, greater than, less than,
        "at least", "at most", between, dividing evenly by
```

Conditions are separate yes/no questions, not one choice, so "even **and** greater than 100" is two
yeses, joined with `and` by the code.

### Round 2, one request: only what the plan needs

Short menus, asked only for the stages that are on: "What should each item of the list become?"
(square, double, add a number, ...), "What single value should be computed from the items?"
(sum, count, largest, ...), "What should be computed from the two numbers?", "In what order...?".
A request whose plan needs nothing more (text, single-number checks) takes one jevos request.

### The code plans

A fixed pipeline, each stage on or off from the answers:

```
source → [keep items where conditions] → [change each item] → finish → [check conditions]

source: xs | the numbers 1..n | a combined with b | n | s
finish: by return type: a value from the items (sum, count, ...), the list (sorted, reversed),
        True/False (any item, every item, contains v, or a value from the items checked)
```

Rules the code applies, the bookkeeping jevos could not do in experiment 7:

- **Conditions on a list filter it**, unless the request checks the list as a whole (any, all, a
  value from it). "The sum of the even numbers" never says "keep", and jevos says no to "keep only
  some items" (0.10), so this cannot come from detection.
- **Each number in the request is used once.** When two parts want the same number, the more
  confident detection gets it. In "add 10 to every number", a false "at least" (0.55) had taken the
  10, leaving "add a number" without one.
- **"Between" uses the two numbers**, lower then higher. With fewer than two numbers it is dropped,
  not the bounds it would replace.
- **An order only when one is asked for.**
- **Types decide the finish**: a list return never ends in a sum, a True/False return always ends
  in a check.
- **Coverage warnings**: a number or detected feature that did not make it into the code is
  reported. Both "add 10" and "product greater than 50" failures above were flagged this way.

### The loop

Simplified from `Planner.generate`:

```python
a1 = ask(request, {"input": choice(INPUTS), "returns": choice(RETURNS),
                   **{f: yes_no(q) for f, q in FLAGS.items()},
                   **{c: yes_no(q) for c, (q, _) in CONDITIONS.items()}})       # one request
conds = [c for c in CONDITIONS if a1[c] >= 0.5]

needed = {}                                                                     # only what is on
if is_list and a1["change_each"] >= 0.5: needed["transform"] = choice(TRANSFORM)
if is_list and returns == "a number":   needed["aggregate"] = choice(AGGREGATE)
...
a2 = ask(request, needed) if needed else {}                                     # one request

numbers = allocate(numbers_in(request), conds, a2, by_confidence=a1)            # code
L = f"[{transform('x')} for x in {source} if {condition('x')}]"                 # code
body = finish(L, returns, a2)                                                   # code
```

## Choosing the yes/no wording

jevos leans toward yes when unsure (its own documentation says so). Condition wordings compared on
12 sample requests:

| Wording | Right yeses | False yeses | Missed |
|---|---|---|---|
| "Does the request involve numbers being even?" | 9 | 39 | 2 |
| "Does the request mention numbers that are even?" | 9 | 28 | 2 |
| **"Does the text of the request say even, or a word with the same meaning?"** | 9 | 11 | 2 |

Asking what the text **says** matches what jevos was trained on (facts stated in a text). Of the
11 false yeses, 10 came from "at least", which now quotes the exact words (`"at least" a number,
or "no less than" a number`). "Between" became a condition of its own, since no wording mapped
"between 10 and 20" to greater + less.

Two of the 12 sample requests were from the held-out set ("check whether a number divides evenly
by 3"; "is the value at least 18?" is from experiment 6's held-out set), so the held-out set is not
fully unseen for the condition wording.

## Results

Same three sets as experiment 7, written before experiment 7's first run:

| | Exp 7 (frame by frame) | **Exp 8 (detect, then plan)** |
|---|---|---|
| Combined (22) | 2 (9%) | **15 (68%)** |
| Basic (14) | 9 (64%) | **11 (79%)** + 1 lucky |
| Held-out (10) | 2 (20%) | **7 (70%)** + 1 lucky |
| jevos requests | 4–34 | **1–2** |
| Median / slowest | 1.9 s / 17 s | **1.5 s / 2.0 s** |

Later, on a fresh set of 15 written for [experiment 9](09-assembly-by-types.md) and run once:
**7/15** + 1 lucky (experiment 9: 10/15).

Lucky passes: "check whether a list has more than 3 items" → `any(x > 3 for x in xs)` (a different
meaning that passes the test), and "square every number in a list" → `sorted([x * x for x in xs])`
(an order nobody asked for, after a false "sort" yes of 0.88).

Combined requests that work now, each built by code from detected parts:

```python
sum([x for x in xs if x % 2 == 0])                 # the sum of the even numbers in a list
len([x for x in xs if x > 10])                     # how many numbers in a list are greater than 10
(sum([x for x in xs if x > 0]) / len([x for x in xs if x > 0]))   # average of the positive numbers
any(x < 0 for x in xs)                             # a list contains a negative number
sum(xs) % 2 == 0                                   # the sum of a list is even
10 < n < 20                                        # a number is between 10 and 20
(n % 2 == 0 and n > 100)                           # even and greater than 100
[x + 10 for x in xs]                               # add 10 to every number
(a * b) > 50                                       # the product of two numbers is greater than 50
[x * x for x in list(range(1, n + 1))]             # the squares of the numbers from 1 to n
s[::-1].upper()                                    # reverse a string and make it uppercase
```

### Development steps (combined / basic / held-out)

| Step | Combined | Basic | Held-out |
|---|---|---|---|
| First version ("involve" wording, filter only on "keep") | 0 of the first try* | | |
| "Says" wording, "between", conditions filter lists | 14 | 11 | 7 |
| Numbers by confidence, "between" fallback, order only when asked | 15 | 11** | 8 |
| Fix: a list result without an order fell into the True/False branch (my bug) | 15 | 12 | 8 |

\* One request tried: `sum(xs)` for the sum of the even numbers, with false yeses for "positive"
and "at least" and a missed "keep".
\** 1 lower than the step before because of the bug fixed in the next row.

## What still fails

| Kind | Requests | Why |
|---|---|---|
| **Outside the pipeline** | largest minus smallest; how many times the largest appears; join a text with its reverse | Two values from one list, or a list used twice: the pipeline has one path. |
| **"Remove" with conditions** | double the even numbers and drop the odd ones; sort after removing the negatives; the largest after removing the negatives | The code cannot tell which condition "remove" belongs to ("drop the odd ones" turned into `not x % 2 == 0`), and "removing the negatives" came out as both "positive" and "negative". |
| **Detection errors** | sum all the numbers → returns a list; count how many times a value appears → input "a list" (no value); sum the squares → "change every item" missed (0.10), "the largest"; the largest absolute value → "change every item" missed; square of the sum → "raise to a power" | Single wrong answers from jevos. Each can be traced to one question. |

## What we learned

- **Combining works when the code plans.** The same model and much the same frames went from 9% to
  68% on combined requests, with fewer jevos calls and faster answers, by changing what jevos is
  asked: from "what comes next?" to "does the request say X?".
- **Ask what the text says.** "Says" wording cut false yeses from 39 to 11 on the same requests.
  It is the question jevos was trained for, and it does not invite its lean toward yes.
- **Errors are now local and visible.** Every failure above traces to one detection answer or one
  missing pipeline shape, often with a coverage warning. In experiment 7 one wrong choice changed
  everything after it.
- **The fixed pipeline is the new ceiling.** 3 of the 7 combined failures are shapes the pipeline
  cannot express.

## Next steps

- **Assemble by types** instead of one fixed pipeline: detected parts bring their frames, and the
  types decide how they connect (two aggregates joined by "minus", a list used twice). This is
  "Version B" from the plan; it would cover the "outside the pipeline" row.
- **"Remove" per condition**: ask "does the request say to remove the odd numbers?" for each
  detected condition, instead of one global "remove".
- **Check uncertain detections**: for answers near 0.5, build both versions, describe each in
  English from the frame labels, and ask jevos yes/no whether the description matches the request.
- A larger held-out set, written fresh.

## How jevos works, in short

From its source (`src/prompt.hpp`, `src/choice.hpp`, `export/jevos_graph.py`):

- A ~0.7-billion-parameter language model (683 MB at 8 bits per weight, 17 layers; a MiniCPM-family
  tokenizer), fine-tuned to produce one token after `Answer:`: `0` (no) or `1` (yes). The export cuts
  its output down to those two tokens, so it cannot generate text.
- Every question is the same prompt: `<evidence>` + the state + `</evidence>`, then `Question:` +
  the instructions + `Answer:`. The result is P(yes).
- A `choice` is one yes/no per option ("Among the candidates, is it this one?" with all candidates
  listed), scaled to sum to 1. A `score` is one "at this level or higher?" per level.
- Its documentation reports 95% on facts stated in the text, 94% on tone, 58% on arithmetic and 60%
  on dates, and a lean toward yes when unsure.

## Run it

```bash
python3 -m system_one_llm.plan "return the sum of the even numbers in a list"
python3 -m system_one_llm.compose_eval --method plan                 # combined set
python3 -m system_one_llm.compose_eval --method plan --set basic
python3 -m system_one_llm.compose_eval --method plan --set heldout -v  # with detection answers
```

Standard library only.
