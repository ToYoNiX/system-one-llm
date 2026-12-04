"""Experiment 8: jevos detects, code plans.

    python3 -m system_one_llm.plan "return the sum of the even numbers in a list"

jevos never chooses the next piece of code. It answers questions about what the request says:
  round 1 (one request): what the function takes and returns (choices), and yes/no questions:
           keep only some items? change every item? numbers 1 to n? reverse the text? ... and one
           yes/no per condition (even, positive, greater than, ...)
  round 2 (one request): only the contents the plan needs, e.g. "What should each item become?"
Code builds a fixed pipeline from the answers:
  source -> [keep items where conditions] -> [change each item] -> finish -> [check conditions]
and checks coverage: every detected feature and every number in the request should be used.
"""
from __future__ import annotations

import argparse
import re
import time
from dataclasses import dataclass, field

from .jevos import Jevos

YES = 0.5

INPUTS = {
    "two numbers": "two separate numbers, a and b",
    "one number": "a single number n",
    "a list": "a list of numbers",
    "a list and a number": "a list of numbers and one more number, such as a value to look for",
    "a text": "a text, such as a word or a sentence",
}
RETURNS = ["a number", "True or False", "a list of numbers", "a text"]

FLAGS = {
    "keep_some": "Does the request ask to keep only some of the items of a list, or to remove some of them?",
    "remove": "Does the request say which items to remove or drop, rather than which items to keep?",
    "change_each": "Does the request ask to change every item of a list in the same way, for example to double, square or add something to each number?",
    "range": "Does the request talk about the whole numbers from 1 up to a number n?",
    "change_number": "Does the request ask to turn the number into another number, for example its square, double, negative or factorial?",
    "order": "Does the request ask to sort the list, or to reverse its order?",
    "reverse_text": "Does the request ask to reverse the text?",
    "upper_text": "Does the request ask to put the text in capital letters?",
    "lower_text": "Does the request ask to put the text in small letters?",
}

# condition name -> (yes/no question, code with {v} for the value checked and {k} for a number).
# Asked as "does the text say ...": "does the request involve ..." got 39 false yeses on 12 sample
# requests, this wording 11, nearly all from "at least", which now quotes the exact words.
SAYS = "Does the text of the request say {}, or a word with the same meaning?"
CONDITIONS = {
    "even": (SAYS.format("even"), "{v} % 2 == 0"),
    "odd": (SAYS.format("odd"), "{v} % 2 != 0"),
    "positive": (SAYS.format("positive"), "{v} > 0"),
    "negative": (SAYS.format("negative"), "{v} < 0"),
    "greater": (SAYS.format("greater than (bigger than, above, more than) a number"), "{v} > {k}"),
    "less": (SAYS.format("less than (smaller than, below, under) a number"), "{v} < {k}"),
    "at_least": ('Does the text of the request say "at least" a number, or "no less than" a number?', "{v} >= {k}"),
    "at_most": ('Does the text of the request say "at most" a number, or "no more than" a number?', "{v} <= {k}"),
    "between": (SAYS.format("between two numbers"), "{lo} < {v} < {hi}"),
    "divisible": (SAYS.format("dividing evenly by (divisible by, a multiple of) a number"), "{v} % {k} == 0"),
}
LOWER_BOUNDS, UPPER_BOUNDS = {"greater", "at_least"}, {"less", "at_most"}

# round-2 menus: English label -> code
TRANSFORM = {"square": "{v} * {v}", "cube": "{v} ** 3", "double": "{v} * 2", "halve": "{v} / 2",
             "negate": "-{v}", "absolute value": "abs({v})", "factorial": "math.factorial({v})",
             "add a number": "{v} + {k}", "subtract a number": "{v} - {k}",
             "multiply by a number": "{v} * {k}", "divide by a number": "{v} / {k}"}
COMBINE = {"add": "a + b", "subtract": "a - b", "multiply": "a * b", "divide": "a / b",
           "remainder (modulo)": "a % b", "raise to a power": "a ** b",
           "the larger one": "max(a, b)", "the smaller one": "min(a, b)"}
AGGREGATE = {"their sum": "sum({L})", "how many there are": "len({L})", "the largest": "max({L})",
             "the smallest": "min({L})", "their average": "(sum({L}) / len({L}))",
             "their product": "math.prod({L})"}
AGGREGATE_WITH_VALUE = {"how many times the number v appears": "{L}.count(v)"}
LIST_RESULT = {"the items as they are": "{L}", "sorted from smallest to largest": "sorted({L})",
               "sorted from largest to smallest": "sorted({L}, reverse=True)",
               "in reverse order": "{L}[::-1]"}
BOOL_FINISH = {"at least one item meets the condition": "any",
               "every item meets the condition": "all",
               "the list contains the number v": "contains",
               "a single value computed from all the items meets the condition": "aggregate"}
TEXT_COUNT = {"the number of words": "len({s}.split())", "the number of characters": "len({s})"}

Q_TRANSFORM_ITEM = "What should each item of the list become?"
Q_TRANSFORM_NUM = "What should the number become?"
Q_COMBINE = "What should be computed from the two numbers?"
Q_AGGREGATE = "What single value should be computed from the items?"
Q_LIST_RESULT = "In what order should the resulting list be returned?"
Q_BOOL_FINISH = "What should be checked about the list?"
Q_TEXT_COUNT = "What should be counted in the text?"
Q_CONDITION = "Which condition does the request ask about?"


def numbers_in(text: str) -> list[str]:
    return list(dict.fromkeys(re.findall(r"-?\d+(?:\.\d+)?", text)))


@dataclass
class Result:
    code: str
    requests: int
    seconds: float
    log: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


class Planner:
    def __init__(self, jevos: Jevos):
        self.jevos = jevos

    def ask(self, request: str, questions: dict) -> dict:
        body = {"model": "jev-latest", "state": f"Request: {request}", "questions": questions}
        return self.jevos._post(body)["answers"]

    def generate(self, request: str) -> Result:
        t0 = time.perf_counter()
        log: list[str] = []
        warnings: list[str] = []
        nums = numbers_in(request)
        used_nums: set[str] = set()

        # ---- round 1: detection -------------------------------------------------------------
        q1 = {"input": {"type": "choice", "instructions": "What does the requested function take as its input?", "criteria": INPUTS},
              "returns": {"type": "choice", "instructions": "What should the requested function return?",
                          "criteria": {r: None for r in RETURNS}}}
        q1 |= {f: {"type": "noul", "instructions": q} for f, q in FLAGS.items()}
        q1 |= {f"cond_{c}": {"type": "noul", "instructions": q} for c, (q, _) in CONDITIONS.items()}
        a1 = self.ask(request, q1)
        inp, ret = a1["input"]["choice"], a1["returns"]["choice"]
        p = {k: v["noul"] for k, v in a1.items() if v["type"] == "noul"}
        flag = {f: p[f] >= YES for f in FLAGS}
        conds = [c for c in CONDITIONS if p[f"cond_{c}"] >= YES]
        if "between" in conds:
            if len(nums) >= 2:  # "between" covers both bounds
                conds = [c for c in conds if c not in LOWER_BOUNDS | UPPER_BOUNDS]
            else:               # unusable: drop it, not the bounds it would replace
                conds.remove("between")
                warnings.append("'between' detected but the request has fewer than two numbers: dropped")
        log.append(f"input: {inp}   returns: {ret}")
        log.append("yes: " + ", ".join(f"{k}={v:.2f}" for k, v in p.items() if v >= YES))
        log.append("no (top): " + ", ".join(f"{k}={v:.2f}" for k, v in sorted(p.items(), key=lambda kv: -kv[1]) if v < YES)[:200])

        # ---- plan: decide which round-2 questions are needed ----------------------------------
        params = {"two numbers": "a, b", "one number": "n", "a list": "xs", "a list and a number": "xs, v", "a text": "s"}[inp]
        listy = inp in ("a list", "a list and a number") or (inp == "one number" and (flag["range"] or ret == "a list of numbers"))
        q2: dict = {}

        def choice(qid: str, question: str, menu: dict) -> None:
            q2[qid] = {"type": "choice", "instructions": question, "criteria": {k: None for k in menu}}

        bool_finish = None
        if inp == "a text":
            if ret == "a number":
                choice("text_count", Q_TEXT_COUNT, TEXT_COUNT)
        elif listy:
            if flag["change_each"]:
                choice("transform", Q_TRANSFORM_ITEM, TRANSFORM)
            if ret == "a number" or ret == "a text":
                choice("aggregate", Q_AGGREGATE, AGGREGATE | (AGGREGATE_WITH_VALUE if inp == "a list and a number" else {}))
            elif ret == "a list of numbers":
                if flag["order"]:  # an order only when one is asked for
                    choice("list_result", Q_LIST_RESULT, LIST_RESULT)
            else:
                choice("bool_finish", Q_BOOL_FINISH, BOOL_FINISH)
                choice("aggregate", Q_AGGREGATE, AGGREGATE)
        else:
            if inp == "two numbers":
                choice("combine", Q_COMBINE, COMBINE)
            if flag["change_number"]:
                choice("transform", Q_TRANSFORM_NUM, TRANSFORM)
        needs_conditions = (ret == "True or False" and inp != "a text") or (listy and flag["keep_some"] and not conds)
        if needs_conditions and not conds:
            choice("condition", Q_CONDITION, {c: None for c in CONDITIONS})

        a2 = self.ask(request, q2) if q2 else {}
        pick = {k: v["choice"] for k, v in a2.items()}
        if pick:
            log.append("round 2: " + ", ".join(f"{k}={v!r}" for k, v in pick.items()))
        if "condition" in pick:
            conds = [pick["condition"]]
            p[f"cond_{pick['condition']}"] = YES

        # ---- numbers: each number in the request is used once; when two parts want one, the
        # more confident detection gets it (a false "at least" took the 10 from "add 10") --------
        alloc: dict[str, str] = {}
        if "between" in conds:
            vals = sorted(nums, key=float)
            alloc["between"] = (vals[0], vals[-1])
            used_nums.update([vals[0], vals[-1]])
        wanting = [(p[f"cond_{c}"], c) for c in conds if "{k}" in CONDITIONS[c][1]]
        if "transform" in pick and "{k}" in TRANSFORM[pick["transform"]]:
            wanting.append((p["change_each"] if listy else p["change_number"], "transform"))
        bounded = any(c in LOWER_BOUNDS for _, c in wanting) and any(c in UPPER_BOUNDS for _, c in wanting)
        for _, who in sorted(wanting, reverse=True):
            free = [n for n in nums if n not in used_nums]
            if not free:
                if who == "transform":
                    warnings.append(f"{pick['transform']!r} needs a number, none left: used 1")
                    alloc[who] = "1"
                else:
                    warnings.append(f"condition {who!r} needs a number, none left: dropped")
                    conds.remove(who)
                continue
            if bounded and who in LOWER_BOUNDS:
                k = min(free, key=float)
            elif bounded and who in UPPER_BOUNDS:
                k = max(free, key=float)
            else:
                k = free[0]
            alloc[who] = k
            used_nums.add(k)

        # ---- build ------------------------------------------------------------------------------
        def condition(v: str) -> str:
            parts = []
            for c in conds:
                code = CONDITIONS[c][1]
                if "{lo}" in code:
                    code = code.replace("{lo}", alloc[c][0]).replace("{hi}", alloc[c][1])
                if "{k}" in code:
                    code = code.replace("{k}", alloc[c])
                parts.append(code.replace("{v}", v))
            if not parts:
                warnings.append("no usable condition: True")
                return "True"
            return parts[0] if len(parts) == 1 else "(" + " and ".join(parts) + ")"

        def transform(v: str) -> str:
            code = TRANSFORM[pick["transform"]]
            return code.replace("{k}", alloc.get("transform", "1")).replace("{v}", v)

        if inp == "a text":
            s = "s"
            if flag["reverse_text"]:
                s = f"{s}[::-1]"
            if flag["upper_text"]:
                s = f"{s}.upper()"
            elif flag["lower_text"]:
                s = f"{s}.lower()"
            if ret == "a number":
                body = TEXT_COUNT[pick["text_count"]].replace("{s}", s)
            elif ret == "True or False":
                body = f"{s} == {s}[::-1]"
            else:
                body = s
        elif listy:
            src = "xs" if inp != "one number" else "list(range(1, n + 1))"
            finish = pick.get("bool_finish")
            bool_kind = BOOL_FINISH.get(finish) if finish else None
            # conditions on a list filter its items, unless the request checks the list as a whole
            # (any / all / a value computed from it); "sum of the even numbers" never says "keep"
            filtering = (flag["keep_some"] or bool(conds)) and bool_kind not in ("any", "all", "aggregate", "contains")
            if filtering and flag["remove"]:
                cond_x = f"not {condition('x')}"
            elif filtering:
                cond_x = condition("x")
            item = transform("x") if "transform" in pick else "x"
            if filtering or item != "x":
                L = f"[{item} for x in {src}" + (f" if {cond_x}" if filtering else "") + "]"
            else:
                L = src
            if ret in ("a number", "a text"):
                body = (AGGREGATE | AGGREGATE_WITH_VALUE)[pick["aggregate"]].replace("{L}", L)
            elif ret == "a list of numbers":
                body = LIST_RESULT[pick.get("list_result", "the items as they are")].replace("{L}", L)
            elif bool_kind in ("any", "all"):
                body = f"{bool_kind}({condition('x')} for x in {L})"
            elif bool_kind == "contains":
                body = f"v in {L}"
            else:
                body = condition(AGGREGATE[pick["aggregate"]].replace("{L}", L))
        else:
            v = COMBINE[pick["combine"]] if inp == "two numbers" else "n"
            if "transform" in pick:
                v = transform(f"({v})" if inp == "two numbers" else v)
            if ret == "True or False":
                body = condition(f"({v})" if inp == "two numbers" and "transform" not in pick else v)
            else:
                body = v

        # ---- coverage -----------------------------------------------------------------------
        for n in nums:
            if n not in body:
                warnings.append(f"number {n} from the request is not used")
        if flag["keep_some"] and not (listy and "if" in body):
            if not (listy and BOOL_FINISH.get(pick.get("bool_finish", "")) in ("any", "all")):
                warnings.append("'keep only some items' was detected but nothing is filtered")
        if flag["change_each"] and "transform" not in pick:
            warnings.append("'change every item' was detected but no list is changed")

        imports = "import math\n\n" if "math." in body else ""
        code = f"{imports}def solve({params}):\n    return {body}\n"
        return Result(code, 1 + (1 if q2 else 0), time.perf_counter() - t0, log, warnings)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("request")
    ap.add_argument("--url", default="http://127.0.0.1:8017")
    ap.add_argument("-q", "--quiet", action="store_true", help="print only the code")
    args = ap.parse_args()
    r = Planner(Jevos(args.url)).generate(args.request)
    if not args.quiet:
        for line in r.log + [f"warning: {w}" for w in r.warnings]:
            print("  " + line)
        print(f"({r.seconds:.2f}s, {r.requests} jevos requests)\n")
    print(r.code, end="")


if __name__ == "__main__":
    main()
