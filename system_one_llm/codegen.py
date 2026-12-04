"""Experiment 6: Python code from templates.

    python3 -m system_one_llm.codegen "write a function that adds two numbers"

1. jevos picks what the function takes (two numbers, one number, a list, a string), then a
   template of that kind from its description ("takes a sorted list and a value and returns the
   position of the value by binary search ..."). --flat skips the first step.
2. jevos fills the template's holes from short menus with English labels ("multiply" -> `*`,
   "greater than a number" -> `x > {value}`). An option can open new holes, like {value}, so the
   templates expand like a small grammar. Numbers come from the request.
3. The function name follows from the choices. The algorithm itself is fixed in the template, so
   the code is valid Python by construction.

Standard library only (no nix shell needed).
"""
from __future__ import annotations

import argparse
import re
import time
from dataclasses import dataclass, field
from typing import Callable

from .jevos import Jevos

NUMBER = "__number__"  # a hole whose options are the numbers in the request


@dataclass
class Hole:
    question: str
    options: dict[str, str] | str  # English label -> code, or NUMBER


@dataclass
class Template:
    description: str
    code: str                                  # {fname} and {hole} placeholders
    holes: dict[str, Hole] = field(default_factory=dict)
    fname: Callable[[dict[str, str]], str] | str = "solve"


def slug(label: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", label.lower().split(" (")[0]).strip("_")


ARITH = {"add": "+", "subtract": "-", "multiply": "*", "divide": "/", "integer divide": "//",
         "remainder (modulo)": "%", "raise to a power": "**"}
TRANSFORM = {"square": "{v} * {v}", "cube": "{v} ** 3", "double": "{v} * 2", "halve": "{v} / 2",
             "negate": "-{v}", "absolute value": "abs({v})", "add one": "{v} + 1",
             "subtract one": "{v} - 1", "square root": "{v} ** 0.5", "convert to text": "str({v})"}
CHECK = {"even": "{v} % 2 == 0", "odd": "{v} % 2 != 0", "positive": "{v} > 0",
         "negative": "{v} < 0", "zero": "{v} == 0",
         "greater than a number": "{v} > {value}", "less than a number": "{v} < {value}",
         "at least a number": "{v} >= {value}", "at most a number": "{v} <= {value}",
         "equal to a number": "{v} == {value}", "not equal to a number": "{v} != {value}"}


def on(var: str, menu: dict[str, str]) -> dict[str, str]:
    return {k: c.replace("{v}", var) for k, c in menu.items()}


TEMPLATES: dict[str, Template] = {
    "arithmetic": Template(
        "takes two numbers a and b and computes one result from both, such as their sum, "
        "difference, product, quotient, remainder, or a to the power of b",
        "def {fname}(a, b):\n    return a {op} b\n",
        {"op": Hole("Which operation does the request ask for?", ARITH)},
        lambda f: slug(f["op"]).replace("raise_to_a_", ""),
    ),
    "larger_or_smaller": Template(
        "takes two numbers a and b and returns whichever of the two is larger, or whichever is smaller",
        "def {fname}(a, b):\n    return a if a {cmp} b else b\n",
        {"cmp": Hole("Does the request want the larger or the smaller number?",
                     {"larger (maximum)": ">=", "smaller (minimum)": "<="})},
        lambda f: "max_of_two" if f["cmp"].startswith("larger") else "min_of_two",
    ),
    "transform_number": Template(
        "takes one number and computes a new number from it, such as its square, double or absolute value",
        "def {fname}(n):\n    return {expr}\n",
        {"expr": Hole("What should the function do to the number?", on("n", TRANSFORM))},
        lambda f: slug(f["expr"]),
    ),
    "check_number": Template(
        "takes one number and answers True or False about it, such as whether it is even, negative, "
        "or greater than some value",
        "def {fname}(n):\n    return {cond}\n",
        {"cond": Hole("Which property should the function check?", on("n", CHECK)),
         "value": Hole("Which number is the condition about?", NUMBER)},
        lambda f: "is_" + slug(f["cond"]).replace("_a_number", ""),
    ),
    "prime": Template(
        "takes one number and answers True or False: whether it is a prime number",
        "def is_prime(n):\n    if n < 2:\n        return False\n    i = 2\n    while i * i <= n:\n"
        "        if n % i == 0:\n            return False\n        i += 1\n    return True\n",
    ),
    "factorial": Template(
        "takes one number n and computes its factorial",
        "def factorial(n):\n    result = 1\n    for i in range(2, n + 1):\n        result *= i\n"
        "    return result\n",
    ),
    "fibonacci": Template(
        "takes one number n and computes the n-th Fibonacci number",
        "def fibonacci(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n"
        "    return a\n",
    ),
    "aggregate_list": Template(
        "takes a list of numbers and computes one value from all of them, such as their sum, the "
        "largest, the average or how many there are",
        "{imports}def {fname}(xs):\n    return {agg}\n",
        {"agg": Hole("Which value should be computed from the list?",
                     {"sum": "sum(xs)", "maximum": "max(xs)", "minimum": "min(xs)",
                      "number of items": "len(xs)", "average": "sum(xs) / len(xs)",
                      "product": "math.prod(xs)"})},
        lambda f: slug(f["agg"]).replace("number_of_items", "count") + "_of_list",  # never `sum`, `max`: built-ins
    ),
    "filter_list": Template(
        "takes a list and returns a shorter list with only the items that meet a condition, such as "
        "the even numbers or the values below some number",
        "def {fname}(xs):\n    return [x for x in xs if {cond}]\n",
        {"cond": Hole("Which items should be kept?", on("x", CHECK)),
         "value": Hole("Which number is the condition about?", NUMBER)},
        lambda f: "keep_" + slug(f["cond"]).replace("_a_number", ""),
    ),
    "map_list": Template(
        "takes a list and returns a list of the same length with every item changed, such as each "
        "number doubled or squared",
        "def {fname}(xs):\n    return [{expr} for x in xs]\n",
        {"expr": Hole("What should be done to every item?", on("x", TRANSFORM))},
        lambda f: slug(f["expr"]) + "_each",
    ),
    "linear_search": Template(
        "takes a list and a value and returns the position of the value, checking the items one by "
        "one; the list does not need to be sorted",
        "def find_index(xs, target):\n    for i, x in enumerate(xs):\n        if x == target:\n"
        "            return i\n    return -1\n",
    ),
    "binary_search": Template(
        "takes a sorted list and a value and returns the position of the value by binary search, "
        "repeatedly halving the range that is searched",
        "def binary_search(xs, target):\n    lo, hi = 0, len(xs) - 1\n    while lo <= hi:\n"
        "        mid = (lo + hi) // 2\n        if xs[mid] == target:\n            return mid\n"
        "        if xs[mid] < target:\n            lo = mid + 1\n        else:\n"
        "            hi = mid - 1\n    return -1\n",
    ),
    "sort_list": Template(
        "takes a list and returns it sorted",
        "def {fname}(xs):\n    return sorted(xs, reverse={desc})\n",
        {"desc": Hole("In which order should the list be sorted?",
                      {"ascending (smallest first)": "False", "descending (largest first)": "True"})},
        lambda f: "sort_" + slug(f["desc"]),
    ),
    "reverse": Template(
        "takes a string or a list and returns it reversed",
        "def reverse(s):\n    return s[::-1]\n",
    ),
    "string_case": Template(
        "takes a string and returns it with its letters changed, such as all uppercase or all lowercase",
        "def {fname}(s):\n    return s.{method}()\n",
        {"method": Hole("How should the letters change?",
                        {"uppercase (all capital letters)": "upper", "lowercase (all small letters)": "lower",
                         "title case (first letter of each word capital)": "title",
                         "swap case (capital becomes small and small becomes capital)": "swapcase"})},
        lambda f: "to_" + slug(f["method"]),
    ),
    "palindrome": Template(
        "takes a string and answers True or False: whether it reads the same forwards and backwards",
        "def is_palindrome(s):\n    return s == s[::-1]\n",
    ),
    "count": Template(
        "takes a list or a string and a value, and counts how many times the value appears",
        "def count_occurrences(xs, target):\n    return xs.count(target)\n",
    ),
}

TEMPLATE_QUESTION = "Which function does the request ask for?"
INPUT_QUESTION = "What does the requested function take as its input?"
# Step 1 of the two-step choice: what the function takes. Most wrong picks in the flat choice were
# templates with the wrong input (a two-number template for "the smallest number in a list").
INPUTS: dict[str, tuple[str, list[str]]] = {
    "two numbers": ("two separate numbers, a and b",
                    ["arithmetic", "larger_or_smaller"]),
    "one number": ("a single number, such as n or x",
                   ["transform_number", "check_number", "prime", "factorial", "fibonacci"]),
    "a list": ("a list or array of items, sometimes with a value to look for",
               ["aggregate_list", "filter_list", "map_list", "linear_search", "binary_search",
                "sort_list", "count", "reverse"]),
    "a string": ("a string of text, such as a word or a sentence",
                 ["string_case", "palindrome", "reverse", "count"]),
}
HOLE_RE = re.compile(r"\{(\w+)\}")


def numbers_in(text: str) -> list[str]:
    return list(dict.fromkeys(re.findall(r"-?\d+(?:\.\d+)?", text))) or ["0"]


@dataclass
class Result:
    code: str
    template: str
    fills: dict[str, str]
    requests: int
    seconds: float
    log: list[str]


class CodeGenerator:
    def __init__(self, jevos: Jevos, flat: bool = False):
        self.jevos = jevos
        self.flat = flat  # one choice over all templates instead of input first, then template

    def generate(self, request: str) -> Result:
        t0 = time.perf_counter()
        log: list[str] = []
        requests = 0

        def choose(state: str, question: str, options: dict[str, str | None]) -> str:
            nonlocal requests
            keys = list(options)
            if len(keys) == 1:
                return keys[0]
            requests += 1
            t = time.perf_counter()
            a = self.jevos.choices(state, {"q": (question, options)})["q"]
            top = sorted(a.probabilities.items(), key=lambda kv: -kv[1])[:3]
            log.append(f"[{time.perf_counter() - t:4.2f}s] {question}  -> {a.choice!r}   "
                       + "  ".join(f"{k}={p:.2f}" for k, p in top))
            return a.choice

        if self.flat:
            names = list(TEMPLATES)
        else:
            kind = choose(f"Request: {request}", INPUT_QUESTION, {k: d for k, (d, _) in INPUTS.items()})
            names = INPUTS[kind][1]
        tid = choose(f"Request: {request}", TEMPLATE_QUESTION, {k: TEMPLATES[k].description for k in names})
        tpl = TEMPLATES[tid]
        code, fills = tpl.code, {}
        # fill holes in order of appearance; a chosen option may bring new holes ({value})
        while True:
            names = [h for h in HOLE_RE.findall(code) if h in tpl.holes]
            if not names:
                break
            name, hole = names[0], tpl.holes[names[0]]
            draft = HOLE_RE.sub(lambda m: "[?]" if m.group(1) == name else
                                ("___" if m.group(1) in tpl.holes else m.group(0)), code)
            draft = draft.replace("{fname}", "solve").replace("{imports}", "")
            state = f"Request: {request}\nCode so far:\n{draft}"
            if hole.options == NUMBER:
                label = choose(state, hole.question, {n: None for n in numbers_in(request)})
                value = label
            else:
                label = choose(state, hole.question, {k: None for k in hole.options})
                value = hole.options[label]
            fills[name] = label
            code = code.replace("{" + name + "}", value, 1)
        fname = tpl.fname(fills) if callable(tpl.fname) else tpl.fname
        code = code.replace("{fname}", fname)
        code = code.replace("{imports}", "import math\n\n" if "math." in code else "")
        return Result(code, tid, fills, requests, time.perf_counter() - t0, log)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("request")
    ap.add_argument("--url", default="http://127.0.0.1:8017")
    ap.add_argument("-q", "--quiet", action="store_true", help="print only the code")
    ap.add_argument("--flat", action="store_true", help="choose among all templates at once (no input step)")
    args = ap.parse_args()
    r = CodeGenerator(Jevos(args.url), flat=args.flat).generate(args.request)
    if not args.quiet:
        print(f"template: {r.template}")
        for line in r.log:
            print("  " + line)
        print(f"({r.seconds:.2f}s, {r.requests} jevos requests)\n")
    print(r.code, end="")


if __name__ == "__main__":
    main()
