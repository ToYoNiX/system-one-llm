# Experiment 6: Python code from templates

**Date:** 2026-12-04
**Code:** `system_one_llm/codegen.py`, `system_one_llm/code_eval.py`
**Result:** met the speed goal (median 1.2 s, all under 2 s). Accuracy 97% on the tuned test set
and 87% on held-out requests (goal 90%).

## Why switch from English to code

Experiments 1–5 kept hitting the same two walls:

- **Too many options.** English has a huge vocabulary, so every blank needed knockouts, hierarchy
  walks and a judge, and a sentence took 20–40 s.
- **No way to check an answer except asking jevos.** The judge was the only measure of quality, and
  it could not see bad grammar or circular answers.

Code removes both. A function is a **template** (the algorithm, fixed and correct) with a few
**holes** that each have a short menu: which operator, which comparison, which number. Each pick is
a classification, which is what jevos is built for. And code can be **run**, so accuracy is
measured by tests, not by a judge.

## Goals

1. **Speed:** median under 2 s per request on this machine (12-thread x86-64 laptop CPU).
2. **Accuracy:** at least 90% of requests, in varied natural wording, produce code that passes its
   tests.

## How it works

### Templates and holes

17 templates. Each has a description that **starts with its inputs**, then says what it computes:

```python
"arithmetic": Template(
    "takes two numbers a and b and computes one result from both, such as their sum, "
    "difference, product, quotient, remainder, or a to the power of b",
    "def {fname}(a, b):\n    return a {op} b\n",
    {"op": Hole("Which operation does the request ask for?",
                {"add": "+", "subtract": "-", "multiply": "*", "divide": "/", ...})},
    lambda f: slug(f["op"]),                       # the function name follows from the choice
),
```

| Input | Templates |
|---|---|
| two numbers | arithmetic, larger or smaller |
| one number | transform (square, double, …), check (even, negative, greater than…), prime, factorial, fibonacci |
| a list | aggregate (sum, max, average, …), filter, map, linear search, binary search, sort, count, reverse |
| a string | change case, palindrome, reverse, count |

Rules for the menus:

- **Options have English labels mapped to code.** Jevos sees `multiply`, the code gets `*`.
  Labels can explain themselves: `"swap case (capital becomes small and small becomes capital)"`.
- **An option can open new holes.** `"greater than a number"` maps to `x > {value}`, which adds a
  `{value}` hole whose options are the numbers in the request. So the templates expand like a small
  grammar.
- **Fixed algorithms have no holes.** Binary search, prime, factorial and fibonacci are written once
  and always correct; jevos only has to recognize the request.

### The loop

Simplified from `CodeGenerator.generate`:

```python
# 1. what does the function take? (4 short options)
kind = choice(f"Request: {request}", "What does the requested function take as its input?",
              {"two numbers": ..., "one number": ..., "a list": ..., "a string": ...})
# 2. which template of that kind? (2 to 8 options)
tid = choice(f"Request: {request}", "Which function does the request ask for?",
             {name: TEMPLATES[name].description for name in INPUTS[kind]})

# 3. fill the holes in order; a chosen option may add new holes ({value})
code = TEMPLATES[tid].code
while hole := first_hole(code):
    draft = code with [?] at this hole and ___ at the others
    label = choice(f"Request: {request}\nCode so far:\n{draft}", hole.question, hole.labels)
    code = code.replace(hole, hole.code_for(label))   # "greater than a number" -> "x > {value}"
code = code.replace("{fname}", fname(choices))
```

A typical request is 2–4 `choice` requests.

```
$ python3 -m system_one_llm.codegen "keep only the numbers greater than 10 from a list"
template: filter_list
  What does the requested function take as its input?  -> 'a list'
  Which function does the request ask for?  -> 'filter_list'
  Which items should be kept?  -> 'greater than a number'
  Which number is the condition about?  (one number in the request: no question asked)

def keep_greater_than(xs):
    return [x for x in xs if x > 10]
```

### Measuring

`code_eval.py` runs every request in a test set, executes the generated code and calls the
function with test inputs:

```python
("keep only the numbers greater than 10 from a list", "filter_list", [(([5, 12, 10, 30],), [12, 30])]),
("binary search for a target in a sorted array", "binary_search",
    [(([1, 3, 5, 7, 9], 7), 3), (([1, 3, 5, 7, 9], 4), -1)]),
```

- **Main set:** 31 requests. Used to find and fix problems.
- **Held-out set:** 15 different requests, written before the fixes and not tuned on. It shows
  whether the fixes carry over to new wording. It was run once before the two-step choice below,
  so it is not entirely unseen for that change.

## Results

| Version | Main set (31) | Held-out (15) | Median | Slowest |
|---|---|---|---|---|
| A. One choice over all templates, descriptions say what the function does | 27/31 (87%)* | — | 1.89 s | 2.19 s |
| B. Descriptions start with the inputs | 30/31 (97%) | 13/15 (87%) | 2.67 s | 3.13 s |
| C. Input first, then template (current) | 30/31 (97%) | 13/15 (87%) | **1.17 s** | **1.81 s** |

\* 26 really: one pass was luck (see below).

### A → B: descriptions that start with the inputs

Version A's errors:

- 3 wrong templates, all with the **wrong kind of input**: "a raised to the power b" → *transform
  one number* (cube); "is the number bigger than 100?" and "the values below 3" → *larger or smaller
  of two numbers*. The descriptions said what the function does, not what it takes.
- **A bug of mine:** "sum all the numbers" produced `def sum(xs): return sum(xs)`. The function
  name hid Python's built-in `sum`, so it called itself forever. Names now end in `_of_list`.
- **A pass by luck:** "convert a string to capital letters" picked *swap case*, which turns "hi"
  into "HI" too. The test now uses "Hi there", and the case labels explain themselves.

Starting every description with its inputs fixed all three wrong templates, but longer descriptions
made the template choice slower (~2.4 s of the 2.7 s).

### B → C: ask about the input first

A `choice` is one yes/no question per option, and each reads its option's description, so 17 long
options cost ~2.4 s. Version C asks two small questions instead: what the function takes (4 short
options), then which template of that kind (2–8). That is **2.3× faster** with the same score, and it
asks the question that caused most errors directly. It also fixed "multiply all numbers from 1 to n
together" (was *list product*, now *factorial*).

### What still fails (version C)

| Request | Got | Expected |
|---|---|---|
| give me the values below 3 | one number: check "less than 3" | a list: filter |
| only keep the positive numbers | one number: check "positive" | a list: filter |
| find the smallest number in a list | a list: filter "at least 0" | a list: aggregate "minimum" |

The first two do not say "list" and are about "values" or "numbers" in the plural: the input step
reads them as one number. The third has the right input, but "smallest" matched the filter's
"condition" more than the aggregate's "largest, average".

## What we learned

- **The architecture is the speed/accuracy dial.** The same model and templates went from 2.7 s to
  1.2 s by splitting one big choice into two small ones. Each extra option costs a yes/no question.
- **Descriptions should state the input shape first.** Most wrong picks were the wrong kind of
  input.
- **Running the code is a much better judge than the judge.** Every failure above came with an
  exact reason (`TypeError`, wrong value), and one "pass" was caught as luck because the test could
  be made stricter.
- **jevos does well on these choices.** Filling holes (operator, comparison, number, sort order) was
  right in every case where the template was right.

## Next steps

- The input step misreads plural requests that do not say "list". Options: describe "a list" by
  its wording ("several values, numbers in the plural"), or ask a yes/no "is the input a
  collection?".
- More templates, and templates made of smaller templates (a loop with a body hole, a condition
  hole), so new functions are built from parts instead of written whole. This is where the "auto
  complete" idea goes next.
- A larger held-out set; 15 requests means one failure moves the score by 7 points.

## Run it

```bash
# jevos server running (see README)
python3 -m system_one_llm.codegen "binary search for a target in a sorted array"
python3 -m system_one_llm.codegen -q "square every number in a list"     # code only
python3 -m system_one_llm.code_eval                                       # main set
python3 -m system_one_llm.code_eval --set heldout
python3 -m system_one_llm.code_eval --flat                                # version B (no input step)
```

Standard library only; no nix shell needed.
