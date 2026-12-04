"""Measure experiment 6: generate code for each request and run it against tests.

    python3 -m system_one_llm.code_eval            # all cases
    python3 -m system_one_llm.code_eval -k search  # cases whose request contains "search"

A case passes when the generated function returns the expected value for every test. The
template named in a case is the one we expect; it is reported, not required (any template whose
code passes is fine).
"""
from __future__ import annotations

import argparse
import statistics
import time

from .codegen import CodeGenerator
from .jevos import Jevos

# (request, expected template, [(args, expected result), ...])
CASES = [
    ("write a function that adds two numbers", "arithmetic", [((2, 3), 5)]),
    ("write a python function to multiply a and b", "arithmetic", [((4, 5), 20)]),
    ("subtract the second number from the first", "arithmetic", [((10, 4), 6)]),
    ("I need a function that returns a raised to the power b", "arithmetic", [((2, 10), 1024)]),
    ("get the remainder when one integer is divided by another", "arithmetic", [((10, 3), 1)]),
    ("return the bigger of two numbers", "larger_or_smaller", [((3, 7), 7), ((9, 2), 9)]),
    ("function to get the minimum of two values", "larger_or_smaller", [((3, 7), 3), ((9, 2), 2)]),
    ("square a number", "transform_number", [((5,), 25)]),
    ("write a function that doubles its input", "transform_number", [((4,), 8)]),
    ("give me the absolute value of x", "transform_number", [((-6,), 6), ((3,), 3)]),
    ("check if a number is even", "check_number", [((4,), True), ((7,), False)]),
    ("tell me whether an integer is negative", "check_number", [((-3,), True), ((2,), False)]),
    ("is the number bigger than 100?", "check_number", [((150,), True), ((100,), False)]),
    ("is this number prime?", "prime", [((7,), True), ((8,), False), ((1,), False)]),
    ("compute the factorial of n", "factorial", [((5,), 120), ((0,), 1)]),
    ("return the nth fibonacci number", "fibonacci", [((10,), 55), ((1,), 1)]),
    ("sum all the numbers in a list", "aggregate_list", [(([1, 2, 3],), 6)]),
    ("find the largest element in an array", "aggregate_list", [(([3, 9, 2],), 9)]),
    ("compute the mean of a list of numbers", "aggregate_list", [(([2, 4, 6],), 4)]),
    ("how many items are in this list", "aggregate_list", [(([7, 7, 7, 7],), 4)]),
    ("keep only the numbers greater than 10 from a list", "filter_list", [(([5, 12, 10, 30],), [12, 30])]),
    ("remove the odd numbers from a list", "filter_list", [(([1, 2, 3, 4],), [2, 4])]),
    ("give me the values below 3", "filter_list", [(([1, 5, 2, 3],), [1, 2])]),
    ("square every number in a list", "map_list", [(([1, 2, 3],), [1, 4, 9])]),
    ("binary search for a target in a sorted array", "binary_search", [(([1, 3, 5, 7, 9], 7), 3), (([1, 3, 5, 7, 9], 4), -1)]),
    ("find the index of an item in an unsorted list", "linear_search", [(([4, 2, 9], 9), 2), (([4, 2, 9], 5), -1)]),
    ("sort a list from largest to smallest", "sort_list", [(([3, 1, 2],), [3, 2, 1])]),
    ("reverse a string", "reverse", [(("abc",), "cba")]),
    ("convert a string to capital letters", "string_case", [(("Hi there",), "HI THERE")]),
    ("check whether a word is a palindrome", "palindrome", [(("level",), True), (("hello",), False)]),
    ("count how many times a value appears in a list", "count", [(([1, 2, 1, 1], 1), 3)]),
]


# Written before the descriptions were revised for CASES, and not used to tune anything: checks
# whether the changes carry over to new wording.
HELDOUT = [
    ("what is x times y", "arithmetic", [((3, 4), 12)]),
    ("divide one number by another", "arithmetic", [((9, 3), 3)]),
    ("which of two numbers is smaller", "larger_or_smaller", [((8, 5), 5)]),
    ("cube a number", "transform_number", [((3,), 27)]),
    ("return the negative of a number", "transform_number", [((4,), -4)]),
    ("check if n is odd", "check_number", [((3,), True), ((4,), False)]),
    ("is the value at least 18?", "check_number", [((18,), True), ((17,), False)]),
    ("multiply all numbers from 1 to n together", "factorial", [((4,), 24)]),
    ("find the smallest number in a list", "aggregate_list", [(([4, -2, 7],), -2)]),
    ("multiply together all the values in an array", "aggregate_list", [(([2, 3, 4],), 24)]),
    ("only keep the positive numbers", "filter_list", [(([-1, 2, 0, 5],), [2, 5])]),
    ("add one to every element of the list", "map_list", [(([1, 2],), [2, 3])]),
    ("sort the numbers in increasing order", "sort_list", [(([3, 1, 2],), [1, 2, 3])]),
    ("make a sentence lowercase", "string_case", [(("Hello World",), "hello world")]),
    ("look up a number in a sorted list quickly", "binary_search", [(([2, 4, 6, 8], 6), 2), (([2, 4, 6, 8], 5), -1)]),
]


def run_tests(code: str, tests) -> tuple[bool, str]:
    ns: dict = {}
    try:
        exec(code, ns)  # code built from our own templates
        fn = [v for k, v in ns.items() if callable(v) and not k.startswith("__") and getattr(v, "__module__", None) is None]
        fn = fn[-1]
        for args, want in tests:
            got = fn(*args)
            if got != want:
                return False, f"{fn.__name__}{args} = {got!r}, expected {want!r}"
    except Exception as e:
        return False, f"{type(e).__name__}: {e}"
    return True, ""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-k", help="only cases whose request contains this text")
    ap.add_argument("--set", choices=["main", "heldout"], default="main")
    ap.add_argument("--flat", action="store_true", help="one choice over all templates (no input step)")
    ap.add_argument("--url", default="http://127.0.0.1:8017")
    args = ap.parse_args()
    gen = CodeGenerator(Jevos(args.url), flat=args.flat)
    cases = [c for c in (CASES if args.set == "main" else HELDOUT) if not args.k or args.k in c[0]]
    rows, times = [], []
    for request, expected, tests in cases:
        r = gen.generate(request)
        ok, why = run_tests(r.code, tests)
        times.append(r.seconds)
        fills = ", ".join(r.fills.values())
        mark = "PASS" if ok else "FAIL"
        tpl = r.template + ("" if r.template == expected else f" (expected {expected})")
        print(f"{mark}  {r.seconds:4.2f}s  {request:52} -> {tpl}{': ' + fills if fills else ''}"
              + (f"\n        {why}" if why else ""), flush=True)
        rows.append(ok)
    n = len(rows)
    times.sort()
    print(f"\npassed {sum(rows)}/{n} ({100 * sum(rows) / n:.0f}%)   "
          f"median {statistics.median(times):.2f}s   p90 {times[int(0.9 * (n - 1))]:.2f}s   max {times[-1]:.2f}s")


if __name__ == "__main__":
    main()
