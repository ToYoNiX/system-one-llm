"""Experiment 9: jevos detects operations, code assembles them by type.

    python3 -m system_one_llm.assemble "return the difference between the largest and smallest numbers in a list"

1. Detection (one jevos request): what the function takes and returns, and one yes/no per
   operation: "Does the text of the request say the largest ...?". An operation can bring several
   frames ("largest" is max(list) and max(a, b); "reverse" works on lists and text).
2. Assembly (code): every program that type-checks, built from the detected operations plus
   structural frames nobody is asked about (keep items where, change each item, and). Each operation
   and each number in the request is used at most once; every input must be used.
3. Scoring (code): how well a program explains the yes/no answers: an operation it uses adds
   log P(yes), one it leaves out adds log P(no); every request number should be used; smaller wins ties.
4. Judging (one jevos request): the best candidates are described in English from their frames, and
   jevos says yes/no whether each does what the request asks. Final: score + log P(judge yes).
"""
from __future__ import annotations

import argparse
import itertools
import math
import re
import time
from dataclasses import dataclass, field

from .jevos import Jevos

NUM, BOOL, LIST, STR = "number", "bool", "list", "text"
K = "bound"  # a number written in the request, as the bound of a comparison ("greater than 10")
SAYS = "Does the text of the request say {}, or a word with the same meaning?"

# operation -> yes/no question
OPS = {
    "sum": SAYS.format("sum, total, add or plus"),
    "count": SAYS.format("count, how many, or the number of"),
    "largest": SAYS.format("largest, biggest, greatest or maximum"),
    "smallest": SAYS.format("smallest, lowest or minimum"),
    "average": SAYS.format("average or mean"),
    "product": SAYS.format("product, multiply or multiplied by"),  # not "times": "how many times"
    "subtract": SAYS.format("subtract, minus or difference"),
    "divide": SAYS.format("divide or divided by"),
    "remainder": SAYS.format("remainder or modulo"),
    "power": SAYS.format("raised to a power, or to the power of"),
    "square": SAYS.format("square or squared"),
    "double": SAYS.format("double or twice"),
    "absolute": SAYS.format("absolute value"),
    "negate": "Does the request ask to turn a number into its negative, for example 5 into -5?",  # not "negative numbers"
    "factorial": SAYS.format("factorial"),
    "occurrences": SAYS.format("how many times a value appears"),
    "contains": SAYS.format("contains, or is in the list"),
    "any": SAYS.format("any, some, or at least one item"),
    "all": SAYS.format("every, all, or each one of the items must"),
    "even": SAYS.format("even"),
    "odd": SAYS.format("odd"),
    "positive": SAYS.format("positive"),
    "negative": SAYS.format("negative numbers"),
    "greater": SAYS.format("greater than (bigger than, above, more than) a number"),
    "less": SAYS.format("less than (smaller than, below, under) a number"),
    "at_least": 'Does the text of the request say "at least" a number, or "no less than" a number?',
    "at_most": 'Does the text of the request say "at most" a number, or "no more than" a number?',
    "between": SAYS.format("between two numbers"),
    "divisible": SAYS.format("dividing evenly by (divisible by, a multiple of) a number"),
    "sort": SAYS.format("sort, sorted or in order"),
    "sort_down": SAYS.format("sort from largest to smallest, or decreasing order"),
    "reverse": SAYS.format("reverse, backwards or reverse order"),
    "range": SAYS.format("the numbers from 1 up to a number"),
    "upper": SAYS.format("uppercase or capital letters"),
    "lower": SAYS.format("lowercase or small letters"),
    "join": SAYS.format("join, combine or put together"),
    "words": SAYS.format("words"),
    "chars": SAYS.format("characters, letters or length of the text"),
    "palindrome": SAYS.format("palindrome, or reads the same backwards"),
}


@dataclass(frozen=True)
class Frame:
    op: str            # the detected operation it belongs to; "" = structural, never asked about
    out: str
    args: tuple        # argument types
    code: str          # {0}, {1}, ... are the arguments
    desc: str          # English, for the judge
    binder: bool = False  # args[1:] are bodies with the item x in scope; args[0] is the list
    also: tuple = ()      # more detected operations this frame explains

    @property
    def ops(self) -> frozenset:
        return frozenset(((self.op,) if self.op else ()) + self.also)


def F(op, out, args, code, desc, binder=False, also=()):
    return Frame(op, out, tuple(args), code, desc, binder, tuple(also))


FRAMES = [
    F("sum", NUM, [LIST], "sum({0})", "the sum of {0}"),
    F("sum", NUM, [NUM, NUM], "({0} + {1})", "{0} plus {1}"),
    F("count", NUM, [LIST], "len({0})", "how many items {0} has"),
    F("largest", NUM, [LIST], "max({0})", "the largest item of {0}"),
    F("largest", NUM, [NUM, NUM], "max({0}, {1})", "the larger of {0} and {1}"),
    F("smallest", NUM, [LIST], "min({0})", "the smallest item of {0}"),
    F("smallest", NUM, [NUM, NUM], "min({0}, {1})", "the smaller of {0} and {1}"),
    F("average", NUM, [LIST], "(sum({0}) / len({0}))", "the average of {0}"),
    F("product", NUM, [LIST], "math.prod({0})", "the product of all items of {0}"),
    F("product", NUM, [NUM, NUM], "({0} * {1})", "{0} times {1}"),
    F("subtract", NUM, [NUM, NUM], "({0} - {1})", "{0} minus {1}"),
    F("divide", NUM, [NUM, NUM], "({0} / {1})", "{0} divided by {1}"),
    F("remainder", NUM, [NUM, NUM], "({0} % {1})", "the remainder of {0} divided by {1}"),
    F("power", NUM, [NUM, NUM], "({0} ** {1})", "{0} to the power of {1}"),
    F("square", NUM, [NUM], "({0} ** 2)", "the square of {0}", also=["power"]),  # squaring is a power
    F("double", NUM, [NUM], "({0} * 2)", "twice {0}"),
    F("absolute", NUM, [NUM], "abs({0})", "the absolute value of {0}"),
    F("negate", NUM, [NUM], "(-{0})", "minus {0}"),
    F("factorial", NUM, [NUM], "math.factorial({0})", "the factorial of {0}"),
    F("occurrences", NUM, [LIST, NUM], "{0}.count({1})", "how many times {1} appears in {0}", also=["count"]),
    F("contains", BOOL, [LIST, NUM], "({1} in {0})", "{0} contains {1}"),
    F("even", BOOL, [NUM], "({0} % 2 == 0)", "{0} is even"),
    F("odd", BOOL, [NUM], "({0} % 2 != 0)", "{0} is odd"),
    F("positive", BOOL, [NUM], "({0} > 0)", "{0} is positive"),
    F("negative", BOOL, [NUM], "({0} < 0)", "{0} is negative"),
    F("greater", BOOL, [NUM, K], "({0} > {1})", "{0} is greater than {1}"),
    F("less", BOOL, [NUM, K], "({0} < {1})", "{0} is less than {1}"),
    F("at_least", BOOL, [NUM, K], "({0} >= {1})", "{0} is at least {1}"),
    F("at_most", BOOL, [NUM, K], "({0} <= {1})", "{0} is at most {1}"),
    F("between", BOOL, [NUM, K, K], "({1} < {0} < {2})", "{0} is between {1} and {2}"),
    F("divisible", BOOL, [NUM, K], "({0} % {1} == 0)", "{0} divides evenly by {1}"),
    F("any", BOOL, [LIST, BOOL], "any({1} for x in {0})", "at least one item x of {0} is such that {1}", True),
    F("all", BOOL, [LIST, BOOL], "all({1} for x in {0})", "every item x of {0} is such that {1}", True),
    F("sort", LIST, [LIST], "sorted({0})", "{0} sorted from smallest to largest"),
    F("sort_down", LIST, [LIST], "sorted({0}, reverse=True)", "{0} sorted from largest to smallest", also=["sort"]),
    F("reverse", LIST, [LIST], "{0}[::-1]", "{0} in reverse order"),
    F("reverse", STR, [STR], "{0}[::-1]", "{0} reversed"),
    F("range", LIST, [NUM], "list(range(1, {0} + 1))", "the whole numbers from 1 to {0}"),
    F("range", LIST, [K, NUM], "list(range({0}, {1} + 1))", "the whole numbers from {0} to {1}"),  # "from 1 to n" uses its 1
    F("upper", STR, [STR], "{0}.upper()", "{0} in capital letters"),
    F("lower", STR, [STR], "{0}.lower()", "{0} in small letters"),
    F("join", STR, [STR, STR], "({0} + {1})", "{0} followed by {1}"),
    F("words", NUM, [STR], "len({0}.split())", "the number of words in {0}"),
    F("chars", NUM, [STR], "len({0})", "the number of characters in {0}"),
    F("palindrome", BOOL, [STR], "({0} == {0}[::-1])", "{0} reads the same forwards and backwards"),
    # structural: never asked about, used when the types need them
    F("", LIST, [LIST, BOOL], "[x for x in {0} if {1}]", "the items x of {0} for which {1}", True),
    F("", LIST, [LIST, BOOL], "[x for x in {0} if not {1}]", "the items x of {0}, leaving out those for which {1}", True),
    F("", LIST, [LIST, NUM], "[{1} for x in {0}]", "the list of {1} for each item x of {0}", True),
    F("", BOOL, [BOOL, BOOL], "({0} and {1})", "{0} and {1}"),
]

INPUTS = {
    "two numbers": ("two separate numbers, a and b", {"a": (NUM, "the first number a"), "b": (NUM, "the second number b")}),
    "one number": ("a single number n", {"n": (NUM, "the number n")}),
    "a list": ("a list of numbers", {"xs": (LIST, "the input list")}),
    "a list and a number": ("a list of numbers and one more number, such as a value to look for",
                            {"xs": (LIST, "the input list"), "v": (NUM, "the given value v")}),
    "a text": ("a text, such as a word or a sentence", {"s": (STR, "the input text")}),
}
RETURNS = {"a number": NUM, "True or False": BOOL, "a list of numbers": LIST, "a text": STR}
JUDGE = "Does this function do exactly what the request asks for? The function returns {}."


@dataclass(frozen=True)
class Term:
    code: str
    desc: str
    type: str
    size: int                  # number of frames
    ops: frozenset             # detected operations used
    nums: frozenset            # request numbers used
    params: frozenset          # inputs used
    uses_x: bool
    head: str                  # the frame at the top ("" for leaves), to forbid a frame inside itself
    const: bool                # only numbers, no input or item


def leaf(code, desc, type_, nums=frozenset(), params=frozenset(), uses_x=False, const=False) -> Term:
    return Term(code, desc, type_, 0, frozenset(), frozenset(nums), frozenset(params), uses_x, "", const)


def fill(t: str, parts: list[str]) -> str:
    return re.sub(r"\{(\d+)\}", lambda m: parts[int(m.group(1))], t)


def enumerate_terms(leaves: list[Term], frames: list[Frame], max_size: int,
                    bodies: dict[str, list[Term]] | None = None) -> list[Term]:
    """All terms up to `max_size` frames, bottom-up. `bodies`: item-scope terms (using x) for binders."""
    by: dict[tuple[str, int], list[Term]] = {}
    seen: set[tuple] = set()

    def add(t: Term) -> None:
        key = (t.code, t.type, t.nums, t.ops)  # the same code can explain different detections
        if key not in seen:
            seen.add(key)
            by.setdefault((t.type, t.size), []).append(t)

    for l in leaves:
        add(l)
    for size in range(1, max_size + 1):
        for f in frames:
            if f.binder and bodies is None:
                continue
            k = len(f.args)
            for split in _compositions(size - 1, k):
                pools = []
                for i, (ty, s) in enumerate(zip(f.args, split)):
                    if f.binder and i > 0:
                        pools.append([b for b in bodies.get(ty, []) if b.size == s])
                    else:
                        pools.append(by.get((ty, s), []))
                if any(not p for p in pools):
                    continue
                for args in itertools.product(*pools):
                    t = _combine(f, args, size)
                    if t is not None:
                        add(t)
    return [t for ts in by.values() for t in ts]


def _compositions(n: int, k: int):
    if k == 1:
        yield (n,)
        return
    for i in range(n + 1):
        for rest in _compositions(n - i, k - 1):
            yield (i,) + rest


def _combine(f: Frame, args: tuple, size: int) -> Term | None:
    ops = frozenset()
    nums = frozenset()
    if f.binder and any(a.code == "x" for a in args[1:]):
        return None                                   # [x for x in xs]: changes nothing
    for a in args:
        if a.head and a.head == (f.op or f.code):   # no frame directly inside itself
            return None
        if ops & a.ops or nums & a.nums:              # each operation and number at most once
            return None
        ops |= a.ops
        nums |= a.nums
    if f.ops & ops:
        return None
    if all(a.const for a in args):                    # nothing computed from constants alone
        return None
    if len({a.code for a in args}) < len(args):
        return None                                   # the same argument twice: a - a, x < x
    if f.op == "between" and float(args[1].code) >= float(args[2].code):
        return None                                   # lower bound first
    if f.binder and not all(a.uses_x for a in args[1:]):
        return None
    uses_x = any(a.uses_x for a in (args[:1] if f.binder else args))
    descs = [a.desc if a.size == 0 else f"({a.desc})" for a in args]  # brackets: (a plus b) squared
    return Term(fill(f.code, [a.code for a in args]), fill(f.desc, descs), f.out, size,
                ops | f.ops, nums,
                frozenset().union(*(a.params for a in args)), uses_x, f.op or f.code, False)


@dataclass
class Result:
    code: str
    requests: int
    seconds: float
    log: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


class Assembler:
    def __init__(self, jevos: Jevos, allow: float = 0.2, max_size: int = 5, body_size: int = 3, judge_top: int = 8):
        self.jevos = jevos
        self.allow = allow          # operations below this P(yes) are never used
        self.max_size = max_size
        self.body_size = body_size
        self.judge_top = judge_top

    def ask(self, request: str, questions: dict) -> dict:
        body = {"model": "jev-latest", "state": f"Request: {request}", "questions": questions}
        return self.jevos._post(body)["answers"]

    def generate(self, request: str) -> Result:
        t0 = time.perf_counter()
        log: list[str] = []
        nums = list(dict.fromkeys(re.findall(r"-?\d+(?:\.\d+)?", request)))

        # 1. detection
        q = {"input": {"type": "choice", "instructions": "What does the requested function take as its input?",
                       "criteria": {k: d for k, (d, _) in INPUTS.items()}},
             "returns": {"type": "choice", "instructions": "What should the requested function return?",
                         "criteria": {r: None for r in RETURNS}}}
        q |= {op: {"type": "noul", "instructions": text} for op, text in OPS.items()}
        a = self.ask(request, q)
        p_in = {k: v for k, v in a["input"]["probabilities"].items()}
        p_ret = {RETURNS[k]: v for k, v in a["returns"]["probabilities"].items()}
        p = {op: min(max(a[op]["noul"], 0.01), 0.99) for op in OPS}
        log.append("input: " + ", ".join(f"{k}={v:.2f}" for k, v in sorted(p_in.items(), key=lambda kv: -kv[1]) if v >= 0.05)
                   + "   returns: " + ", ".join(f"{k}={v:.2f}" for k, v in sorted(p_ret.items(), key=lambda kv: -kv[1]) if v >= 0.05))

        # 2. assembly, for every likely input; every return type is a candidate, scored by P(type)
        def build(allowed: set[str]) -> list[tuple[str, Term]]:
            frames = [f for f in FRAMES if not f.op or f.op in allowed]
            out = []
            for inp, pi in p_in.items():
                if pi < 0.1 and inp != max(p_in, key=p_in.get):
                    continue
                params = INPUTS[inp][1]
                top = [leaf(n, d, t, params={n}) for n, (t, d) in params.items()]
                top += [leaf(n, n, NUM, nums={n}, const=True) for n in nums]
                top += [leaf(n, n, K, nums={n}, const=True) for n in nums]
                # inside an item body: the item x, numbers and number inputs (no lists)
                item = [t for t in top if t.type != LIST] + [leaf("x", "x", NUM, uses_x=True)]
                bodies: dict[str, list[Term]] = {}
                for t in enumerate_terms(item, [f for f in frames if not f.binder], self.body_size):
                    if t.uses_x:
                        bodies.setdefault(t.type, []).append(t)
                for t in enumerate_terms(top, frames, self.max_size, bodies):
                    if t.size > 0 and t.params == frozenset(params) and t.type in p_ret:
                        out.append((inp, t))
            return out

        allowed = {op for op in OPS if p[op] >= self.allow}
        cands = build(allowed)
        if not cands:  # nothing explains the answers: accept weaker detections
            allowed = {op for op in OPS if p[op] >= 0.02}
            cands = build(allowed)
            log.append("no candidate with the detected operations; retried with weaker ones")
        log.append("detected: " + ", ".join(f"{op}={p[op]:.2f}" for op in sorted(allowed, key=lambda o: -p[o])))
        log.append(f"{len(cands)} candidates")
        if not cands:
            return Result("", 1, time.perf_counter() - t0, log, ["no program fits the detected operations"])

        # 3. scoring: how well each candidate explains the detection answers
        def score(c: tuple[str, Term]) -> float:
            inp, t = c
            s = math.log(max(p_in[inp], 0.01)) + math.log(max(p_ret[t.type], 0.01))
            s += sum(math.log(p[op]) if op in t.ops else math.log(1 - p[op]) for op in allowed)
            s += sum(math.log(0.95) if n in t.nums else math.log(0.05) for n in nums)
            return s - 0.3 * t.size

        cands.sort(key=lambda c: (-score(c), c[1].size, len(c[1].code)))
        best = cands[: self.judge_top]

        # 4. judging
        jq = {f"c{i}": {"type": "noul", "instructions": JUDGE.format(t.desc)} for i, (_, t) in enumerate(best)}
        ja = self.ask(request, jq)
        judged = []
        for i, c in enumerate(best):
            pj = min(max(ja[f"c{i}"]["noul"], 0.01), 0.99)
            judged.append((score(c) + math.log(pj), score(c), pj, c))
        judged.sort(key=lambda x: -x[0])
        for final, sc, pj, (_, t) in judged:
            log.append(f"{final:7.2f} = {sc:6.2f} + log {pj:.2f}   {t.code}")
        inp, chosen = judged[0][3]
        imports = "import math\n\n" if "math." in chosen.code else ""
        code = f"{imports}def solve({', '.join(INPUTS[inp][1])}):\n    return {chosen.code}\n"
        warnings = [f"number {n} from the request is not used" for n in nums if n not in chosen.nums]
        warnings += [f"'{op}' detected ({p[op]:.2f}) but not used" for op in allowed if p[op] >= 0.5 and op not in chosen.ops]
        return Result(code, 2, time.perf_counter() - t0, log, warnings)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("request")
    ap.add_argument("--url", default="http://127.0.0.1:8017")
    ap.add_argument("-q", "--quiet", action="store_true", help="print only the code")
    args = ap.parse_args()
    r = Assembler(Jevos(args.url)).generate(args.request)
    if not args.quiet:
        for line in r.log + [f"warning: {w}" for w in r.warnings]:
            print("  " + line)
        print(f"({r.seconds:.2f}s, {r.requests} jevos requests)\n")
    print(r.code, end="")


if __name__ == "__main__":
    main()
