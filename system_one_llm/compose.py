"""Experiment 7: frame-by-frame generation of Python expressions.

    python3 -m system_one_llm.compose "return the sum of the even numbers in a list"

Every blank has a type (number, True/False, list, text) and is filled with either a variable, a
number from the request, or another frame of that type, which brings its own blanks:

    return [?]                              -> "the sum of a list"            sum([?])
    sum([?])                                -> "the items of a list that meet a condition"
    sum([x for x in [?] if ___])            -> "the input list xs"
    sum([x for x in xs if [?]])             -> "a number is even"             [?] % 2 == 0
    sum([x for x in xs if [?] % 2 == 0])    -> "the current item x"

jevos makes one choice per blank, top-down and left to right. Only expressions: no statements
(loops, if blocks, several lines), so the function body is a single `return`.
"""
from __future__ import annotations

import argparse
import re
import time
from dataclasses import dataclass, field

from .jevos import MAX_OPTIONS, Jevos

NUM, BOOL, LIST, STR = "number", "bool", "list", "text"
TYPE_WORDS = {NUM: "a number", BOOL: "True or False", LIST: "a list of numbers", STR: "a text"}
X = "x"  # a hole marked (type, X) has the current item x in scope


@dataclass(frozen=True)
class Frame:
    label: str
    type: str
    code: str                      # {0}, {1}, ... are the holes, filled in index order
    holes: tuple = ()              # (type, role) or (type, role, X) per index


def F(label, type_, code, *holes) -> Frame:
    return Frame(label, type_, code, holes)


# Each hole says what it is for ("the list whose items are added up"): the question for that hole
# is about its role, not the whole request (experiment 7's first run, with one generic question
# for every hole, picked the frame matching the whole request at every level).
FRAMES = [
    # numbers
    F("add two numbers", NUM, "({0} + {1})", (NUM, "the first number to add"), (NUM, "the second number to add")),
    F("subtract one number from another", NUM, "({0} - {1})",
      (NUM, "the number to subtract from"), (NUM, "the number to subtract")),
    F("multiply two numbers", NUM, "({0} * {1})",
      (NUM, "the first number to multiply"), (NUM, "the second number to multiply")),
    F("divide one number by another", NUM, "({0} / {1})", (NUM, "the number to divide"), (NUM, "the number to divide by")),
    F("the remainder of dividing one number by another", NUM, "({0} % {1})",
      (NUM, "the number to divide"), (NUM, "the number to divide by")),
    F("a number raised to a power", NUM, "({0} ** {1})", (NUM, "the base number"), (NUM, "the power to raise it to")),
    F("the absolute value of a number", NUM, "abs({0})", (NUM, "the number whose absolute value is taken")),
    F("the factorial of a number", NUM, "math.factorial({0})", (NUM, "the number whose factorial is computed")),
    F("the sum of a list", NUM, "sum({0})", (LIST, "the list whose items are added up")),
    F("the product of a list", NUM, "math.prod({0})", (LIST, "the list whose items are multiplied together")),
    F("the largest item of a list", NUM, "max({0})", (LIST, "the list whose largest item is taken")),
    F("the smallest item of a list", NUM, "min({0})", (LIST, "the list whose smallest item is taken")),
    F("how many items a list has", NUM, "len({0})", (LIST, "the list whose items are counted")),
    F("the average of a list", NUM, "(sum({0}) / len({0}))", (LIST, "the list whose average is taken")),
    F("how many times a number appears in a list", NUM, "{0}.count({1})",
      (LIST, "the list to search"), (NUM, "the number whose appearances are counted")),
    F("the number of words in a text", NUM, "len({0}.split())", (STR, "the text whose words are counted")),
    F("the number of characters in a text", NUM, "len({0})", (STR, "the text whose characters are counted")),
    F("one number if a condition is true, otherwise another number", NUM, "({1} if {0} else {2})",
      (BOOL, "the condition that decides"), (NUM, "the number returned when the condition is true"),
      (NUM, "the number returned when the condition is false")),
    # True / False
    F("a number is even", BOOL, "{0} % 2 == 0", (NUM, "the number that is checked for being even")),
    F("a number is odd", BOOL, "{0} % 2 != 0", (NUM, "the number that is checked for being odd")),
    F("a number is positive", BOOL, "{0} > 0", (NUM, "the number that is checked for being positive")),
    F("a number is negative", BOOL, "{0} < 0", (NUM, "the number that is checked for being negative")),
    F("a number is greater than another", BOOL, "{0} > {1}",
      (NUM, "the number that should be the greater one"), (NUM, "the number it must be greater than")),
    F("a number is less than another", BOOL, "{0} < {1}",
      (NUM, "the number that should be the smaller one"), (NUM, "the number it must be less than")),
    F("a number is at least another", BOOL, "{0} >= {1}",
      (NUM, "the number that should be at least the other"), (NUM, "the lowest allowed value")),
    F("a number is at most another", BOOL, "{0} <= {1}",
      (NUM, "the number that should be at most the other"), (NUM, "the highest allowed value")),
    F("two numbers are equal", BOOL, "{0} == {1}", (NUM, "the first number compared"), (NUM, "the number it must equal")),
    F("two numbers are different", BOOL, "{0} != {1}",
      (NUM, "the first number compared"), (NUM, "the number it must differ from")),
    F("both conditions are true", BOOL, "({0} and {1})",
      (BOOL, "the first condition that must be true"), (BOOL, "the second condition that must also be true")),
    F("at least one of two conditions is true", BOOL, "({0} or {1})",
      (BOOL, "the first of the two conditions"), (BOOL, "the second of the two conditions")),
    F("a condition is false", BOOL, "not {0}", (BOOL, "the condition that must be false")),
    F("some item of a list meets a condition", BOOL, "any({1} for x in {0})",
      (LIST, "the list to check"), (BOOL, "the condition that at least one item x must meet", X)),
    F("every item of a list meets a condition", BOOL, "all({1} for x in {0})",
      (LIST, "the list to check"), (BOOL, "the condition that every item x must meet", X)),
    F("a list contains a number", BOOL, "{1} in {0}", (LIST, "the list to search"), (NUM, "the number to look for")),
    F("a text reads the same forwards and backwards", BOOL, "{0} == {0}[::-1]", (STR, "the text to check")),
    # lists
    F("the items of a list that meet a condition", LIST, "[x for x in {0} if {1}]",
      (LIST, "the list whose items are kept or dropped"), (BOOL, "the condition an item x must meet to be kept", X)),
    F("every item of a list changed in the same way", LIST, "[{1} for x in {0}]",
      (LIST, "the list whose items are changed"), (NUM, "what each item x becomes", X)),
    F("the items of a list that meet a condition, each changed in the same way", LIST, "[{2} for x in {0} if {1}]",
      (LIST, "the list whose items are kept or dropped"), (BOOL, "the condition an item x must meet to be kept", X),
      (NUM, "what each kept item x becomes", X)),
    F("a list sorted from smallest to largest", LIST, "sorted({0})", (LIST, "the list to sort")),
    F("a list sorted from largest to smallest", LIST, "sorted({0}, reverse=True)", (LIST, "the list to sort")),
    F("a list in reverse order", LIST, "{0}[::-1]", (LIST, "the list to reverse")),
    F("the whole numbers from 1 up to a number", LIST, "list(range(1, {0} + 1))", (NUM, "the last number of the range")),
    # text
    F("a text in capital letters", STR, "{0}.upper()", (STR, "the text to put in capital letters")),
    F("a text in small letters", STR, "{0}.lower()", (STR, "the text to put in small letters")),
    F("a text reversed", STR, "{0}[::-1]", (STR, "the text to reverse")),
    F("two texts joined together", STR, "({0} + {1})", (STR, "the first text"), (STR, "the text added after it")),
    F("a number written as text", STR, "str({0})", (NUM, "the number written as text")),
]

CONST = "a number written in the request"

# input name -> (description, parameters: name -> (type, label))
INPUTS = {
    "two numbers": ("two separate numbers, a and b",
                    {"a": (NUM, "the first input number a"), "b": (NUM, "the second input number b")}),
    "one number": ("a single number n", {"n": (NUM, "the input number n")}),
    "a list": ("a list of numbers", {"xs": (LIST, "the input list xs")}),
    "a list and a number": ("a list of numbers and one more number, such as a value to look for",
                            {"xs": (LIST, "the input list xs"), "v": (NUM, "the input number v")}),
    "a text": ("a text, such as a word or a sentence", {"s": (STR, "the input text s")}),
}
RETURNS = {"a number": NUM, "True or False": BOOL, "a list of numbers": LIST, "a text": STR}


@dataclass
class Hole:
    type: str
    scope: dict[str, tuple[str, str]]
    depth: int
    role: str = "the value the function returns"
    parent: str | None = None           # the label of the frame this hole belongs to
    code: str | None = None             # the chosen frame's code, once filled
    children: list["Hole"] = field(default_factory=list)


def render(h: Hole, current: Hole | None) -> str:
    if h.code is None:
        return "[?]" if h is current else "___"
    return re.sub(r"\{(\d+)\}", lambda m: render(h.children[int(m.group(1))], current), h.code)


def next_hole(h: Hole) -> Hole | None:
    if h.code is None:
        return h
    for c in h.children:
        if (n := next_hole(c)) is not None:
            return n
    return None


def numbers_in(text: str) -> list[str]:
    return list(dict.fromkeys(re.findall(r"-?\d+(?:\.\d+)?", text) + ["0", "1", "2"]))


@dataclass
class Result:
    code: str
    choices: list[str]
    requests: int
    seconds: float
    log: list[str]


class Composer:
    def __init__(self, jevos: Jevos, max_depth: int = 6, max_steps: int = 25):
        self.jevos = jevos
        self.max_depth = max_depth
        self.max_steps = max_steps

    def generate(self, request: str) -> Result:
        t0 = time.perf_counter()
        log: list[str] = []
        picks: list[str] = []
        requests = 0

        def choose(state: str, question: str, options: dict[str, str | None]) -> str:
            nonlocal requests
            if len(options) == 1:
                return next(iter(options))
            assert len(options) <= MAX_OPTIONS, f"{len(options)} options"
            requests += 1
            t = time.perf_counter()
            a = self.jevos.choices(state, {"q": (question, options)})["q"]
            top = sorted(a.probabilities.items(), key=lambda kv: -kv[1])[:3]
            log.append(f"[{time.perf_counter() - t:4.2f}s] {a.choice!r:45} "
                       + "  ".join(f"{k[:28]}={p:.2f}" for k, p in top))
            return a.choice

        given = f"Request: {request}"
        kind = choose(given, "What does the requested function take as its input?",
                      {k: d for k, (d, _) in INPUTS.items()})
        params = INPUTS[kind][1]
        ret = RETURNS[choose(given, "What should the requested function return?",
                             {k: None for k in RETURNS})]
        picks += [kind, f"returns {ret}"]
        root = Hole(ret, dict(params), 0)
        header = f"def solve({', '.join(params)}):\n    return "

        for _ in range(self.max_steps):
            h = next_hole(root)
            if h is None:
                break
            options: dict[str, tuple[str, tuple]] = {}
            # a function that returns its input or a fixed number is never what is asked
            if h.depth > 0:
                for name, (t, label) in h.scope.items():
                    if t == h.type:
                        options[label] = (name, ())
                if h.type == NUM:
                    options[CONST] = ("__const__", ())
            if h.depth < self.max_depth or not options:
                for f in FRAMES:
                    # no frame directly inside itself: sorted(sorted(...)), not not, ... or ... or
                    if f.type == h.type and f.label != h.parent:
                        options[f.label] = (f.code, f.holes)
            draft = header + render(root, h)
            state = f"{given}\nCode so far:\n{draft}"
            question = (f"In the code, [?] is {h.role}. What should replace [?]? "
                        f"It must be {TYPE_WORDS[h.type]}.")
            label = choose(state, question, {k: None for k in options})
            code, holes = options[label]
            if code == "__const__":
                code = choose(state, f"In the code, [?] is {h.role}. Which number should replace it?",
                              {n: None for n in numbers_in(request)})
                label = code
            picks.append(label)
            h.code = code
            for spec in holes:
                t, role, binds = (spec + (None,))[:3]
                scope = dict(h.scope)
                if binds == X:
                    scope["x"] = (NUM, "the current item x of the list")
                h.children.append(Hole(t, scope, h.depth + 1, role, label))
        else:
            raise RuntimeError(f"not finished after {self.max_steps} choices: {render(root, None)}")

        body = render(root, None)
        imports = "".join(f"import {m}\n\n" for m in ("math",) if f"{m}." in body)
        code = f"{imports}{header}{body}\n"
        return Result(code, picks, requests, time.perf_counter() - t0, log)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("request")
    ap.add_argument("--url", default="http://127.0.0.1:8017")
    ap.add_argument("-q", "--quiet", action="store_true", help="print only the code")
    args = ap.parse_args()
    r = Composer(Jevos(args.url)).generate(args.request)
    if not args.quiet:
        for line in r.log:
            print("  " + line)
        print(f"({r.seconds:.2f}s, {r.requests} jevos requests)\n")
    print(r.code, end="")


if __name__ == "__main__":
    main()
