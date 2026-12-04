# Experiment 7: Frame-by-frame generation

**Date:** 2026-12-04
**Code:** `system_one_llm/compose.py`, `system_one_llm/compose_eval.py`
**Result:** failed at what it was for. Requests that need frames inside frames: 2/22 (9%), and
those 2 are one-frame answers. Requests one frame answers: 9/14 (64%).

## Why

[Experiment 6](06-python-templates.md) could only return one of its 17 prewritten functions: no
template inside another, so "the sum of the even numbers" was impossible. Word-by-word generation
([experiment 1](01-word-by-word-generation.md)) could combine anything but had no structure. This
experiment combines both: generation one **frame** at a time, where each blank of a frame is filled
with a variable, a number, or **another frame** with its own blanks.

```
return [?]                              -> "the sum of a list"                         sum([?])
sum([?])                                -> "the items of a list that meet a condition"
sum([x for x in [?] if ___])            -> "the input list xs"
sum([x for x in xs if [?]])             -> "a number is even"                          [?] % 2 == 0
sum([x for x in xs if [?] % 2 == 0])    -> "the current item x"
```

## How it works

### Typed frames

47 small frames, each with an English label, a result type and typed blanks:

```python
F("the sum of a list", NUM, "sum({0})", (LIST, "the list whose items are added up")),
F("the items of a list that meet a condition", LIST, "[x for x in {0} if {1}]",
  (LIST, "the list whose items are kept or dropped"),
  (BOOL, "the condition an item x must meet to be kept", X)),       # X: the item x is in scope
F("a number is even", BOOL, "{0} % 2 == 0", (NUM, "the number that is checked for being even")),
```

Types: number, True/False, list of numbers, text. A blank is only offered frames of its type, so
every program is valid Python, and each menu stays under 26 options. Besides frames, a blank can
take a variable in scope ("the input list xs", and "the current item x" inside list frames) or, for
numbers, a number from the request (plus 0, 1, 2).

Only expressions: the function body is one `return`. No statements (loops, `if` blocks, several
lines), so algorithms like binary search cannot be built.

### The loop

Simplified from `Composer.generate`:

```python
kind = choice(request, "What does the requested function take as its input?", INPUTS)   # as experiment 6
ret  = choice(request, "What should the requested function return?", RETURNS)
root = Hole(ret, scope=params)

while (h := next_empty_hole(root)) is not None:             # depth first, left to right
    options = frames_of_type(h.type) + variables_of_type(h.scope, h.type) + [number from request]
    draft   = render(root, current=h)                       # [?] here, ___ at other empty holes
    label   = choice(f"Request: {request}\nCode so far:\n{draft}",
                     f"In the code, [?] is {h.role}. What should replace [?]?", options)
    h.fill(label)                                           # a frame adds child holes with their roles
```

At most 25 choices per request.

### Tests

Three sets, all written before the first run, and code is run against tests as in experiment 6:

- **combined** (22): need frames inside frames, e.g. "return the sum of the even numbers in a list",
  "count how many numbers in a list are greater than 10", "reverse a string and make it uppercase".
- **basic** (14): one frame is enough (experiment 6's requests that frames can express).
- **held-out** (10): more combined requests, not used to change anything. It was run with both
  versions below, so the second run is not entirely unseen.

## Results

| Version | Combined (22) | Basic (14) | Held-out (10) | Median |
|---|---|---|---|---|
| 1. One question for every blank ("What should replace [?]?") | 2 (9%) | 4 (29%) | 2 (20%) | 1.8 s |
| 2. Each blank says what it is for; two grammar rules | 2 (9%) | 9 (64%) | 2 (20%) | 1.9 s |

Several passes were luck: `return 2` for "count the numbers greater than 10" (the test list had two),
and `min(xs)` for "the smallest even number" (the smallest number in the test list was even).

### Version 1: the same frame again and again

```
reverse a string                   -> s[::-1][::-1][::-1][::-1][::-1][::-1]
sort a list after removing ...     -> sorted(sorted(sorted(sorted(sorted(xs)))))
check if a number is between ...   -> (((((___ or ___) or ___) or ___) or ...   (25-choice limit)
sum the squares of ...             -> 2
```

Experiment 1's failure, one level up. With the same question at every blank, jevos picks the
option that matches the **whole request** ("reverse" → "a text reversed") at every level, or a
short generic option ("a number written in the request") at the top.

### Version 2: roles and two rules

Changes:

- **Each blank says what it is for**, and the question is about that role: "In the code, [?] is
  the list whose items are added up. What should replace [?]?" Experiment 6's specific hole
  questions ("Which operation does the request ask for?") were the part that worked.
- **No frame directly inside itself** (`sorted(sorted(...))`, `not not`, `or` inside `or`). Cost:
  `a + b + c` cannot be built.
- **The top-level return is never a bare input or constant**: a function that returns its input or
  a fixed number is never what is asked.

That fixed the one-frame requests (4 → 9 of 14): `a + b`, `a * b`, `n % 2 == 0`,
`math.factorial(n)`, `max(xs)`, `s.upper()`, `s == s[::-1]`, `len(s.split())`.

It did not help the combined requests at all:

| Request | Generated | Needed |
|---|---|---|
| return the sum of the even numbers in a list | `sum(xs)` | `sum([x for x in xs if x % 2 == 0])` |
| compute the average of the positive numbers in a list | `(sum(xs) / len(xs))` | the same, of the positive items |
| find the largest absolute value in a list | `abs(max(xs))` | `max([abs(x) for x in xs])` |
| reverse a string and make it uppercase | `s[::-1]` | `s[::-1].upper()` |
| add 10 to every number in a list | `[10 for x in xs]` | `[x + 10 for x in xs]` |
| square every number in a list *(basic)* | `[2 for x in xs]` | `[x * x for x in xs]` |
| return the numbers from 1 to n | 25-choice limit: `list(range(1, (___ if (___ in [x for x in ...` | `list(range(1, n + 1))` |

## What we learned

### jevos does not split the request between the blanks

At each blank, jevos sees the whole request and the draft, and answers the role question. What it
does not do is work out **which part of the request this blank is responsible for**, and which
parts are already handled:

- **Too little:** in `sum([?])` the blank is "the list whose items are added up". The right answer
  is "the even items of the list", a frame. jevos picks "the input list xs": literally true, and the
  "even" part of the request is lost. Every combined request failed this way at least once.
- **Too much:** where the input variable was right, it often picked another frame instead, and the
  nesting ran until the 25-choice limit.
- **Request numbers win over the item:** "add 10 to every number" → `[10 for x in xs]`. The 10 is
  in the request, so "a number written in the request" matches better than "the current item x".

This is the same thing experiments 1 and 7.1 showed, now with specific questions: jevos answers
each choice well on its own, but nothing in a choice tells it how the parts fit together. A
classifier picks the option that best matches the text; splitting a request into parts and giving
each blank its part is a different skill.

### One frame is fine

When the answer is one frame with variables in its blanks, the choices are right (version 2's basic
set; experiment 6). So the trouble starts exactly when one answer needs two frames.

### Speed is not the problem here

Finished requests take 1–3 s (4–8 choices). The slow ones are runaways that nest until the limit
(up to 17 s, 34 choices).

## Options from here

1. **A fixed shape with optional stages, switched by yes/no questions.** Many requests have the
   same shape: *take a list → keep some items → change each item → combine into one value*. Ask
   jevos yes/no questions it is good at: "Does the request keep only some items?", "Does it change
   each item?", "Does it combine the items into one value?", and fill each stage from a menu as in
   experiment 6. The combining comes from the shape, not from jevos; it covers 13 of the 22
   combined requests.
2. **Tell each blank which part of the request is still open.** For example, ask yes/no before
   filling a list blank: "Is the list in the request the whole input, or only some of its items?"
   This keeps free nesting but needs a question per kind of blank.
3. **Check whole candidates.** Build several candidate programs, describe each in English from the
   frame labels ("the sum of the items of xs that are even"), and ask jevos yes/no whether the
   description matches the request. jevos was good at rejecting wrong whole sentences
   (experiment 2), but bad at ranking roughly-right ones.

## Run it

```bash
python3 -m system_one_llm.compose "return the sum of the even numbers in a list"
python3 -m system_one_llm.compose_eval                    # combined set
python3 -m system_one_llm.compose_eval --set basic
python3 -m system_one_llm.compose_eval --set heldout
```

Standard library only. `compose.py` is version 2; version 1 differs only in the hole questions and
the two rules.
