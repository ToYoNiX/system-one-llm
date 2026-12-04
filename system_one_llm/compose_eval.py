"""Measure experiment 7: frame-by-frame generation, run against tests.

    python3 -m system_one_llm.compose_eval                 # combined requests
    python3 -m system_one_llm.compose_eval --set basic     # requests one template used to cover
    python3 -m system_one_llm.compose_eval --set heldout   # combined requests, never tuned on
    python3 -m system_one_llm.compose_eval --set fresh     # written after experiment 9's tuning
    python3 -m system_one_llm.compose_eval --method plan   # experiment 8 on the same sets
    python3 -m system_one_llm.compose_eval --method assemble   # experiment 9

All three sets were written before the first run.
"""
from __future__ import annotations

import argparse
import statistics

from .code_eval import run_tests
from .compose import Composer
from .jevos import Jevos
from .assemble import Assembler
from .plan import Planner

# requests that need frames inside frames; no single experiment-6 template answers them
COMBINED = [
    ("return the sum of the even numbers in a list", [(([1, 2, 3, 4],), 6)]),
    ("count how many numbers in a list are greater than 10", [(([5, 12, 30],), 2)]),
    ("compute the average of the positive numbers in a list", [(([-2, 2, 4],), 3)]),
    ("return the square of the sum of two numbers", [((2, 3), 25)]),
    ("find the largest absolute value in a list", [(([-7, 3, 5],), 7)]),
    ("double every even number in a list and drop the odd ones", [(([1, 2, 3, 4],), [4, 8])]),
    ("check whether a list contains a negative number", [(([1, -1],), True), (([1, 2],), False)]),
    ("return the difference between the largest and smallest numbers in a list", [(([3, 9, 1],), 8)]),
    ("count the words in a sentence", [(("the cat sat",), 3)]),
    ("reverse a string and make it uppercase", [(("abc",), "CBA")]),
    ("check whether the sum of a list is even", [(([1, 3],), True), (([1, 2],), False)]),
    ("return the larger of two numbers", [((3, 7), 7), ((9, 2), 9)]),
    ("check if a number is between 10 and 20", [((15,), True), ((25,), False), ((5,), False)]),
    ("sum the squares of the numbers in a list", [(([1, 2, 3],), 14)]),
    ("check if every number in a list is positive", [(([1, 2],), True), (([1, -2],), False)]),
    ("how many times does the largest number appear in a list", [(([3, 5, 5, 1],), 2)]),
    ("add 10 to every number in a list", [(([1, 2],), [11, 12])]),
    ("return the numbers from 1 to n", [((3,), [1, 2, 3])]),
    ("return the sum of all numbers from 1 to n", [((4,), 10)]),
    ("check whether a number is even and greater than 100", [((102,), True), ((101,), False), ((4,), False)]),
    ("sort a list after removing the negative numbers", [(([3, -1, 2],), [2, 3])]),
    ("check whether a word is a palindrome", [(("level",), True), (("hello",), False)]),
]

# what experiment 6 covered with one template each, and frames can also build
BASIC = [
    ("write a function that adds two numbers", [((2, 3), 5)]),
    ("write a python function to multiply a and b", [((4, 5), 20)]),
    ("square a number", [((5,), 25)]),
    ("check if a number is even", [((4,), True), ((7,), False)]),
    ("compute the factorial of n", [((5,), 120)]),
    ("sum all the numbers in a list", [(([1, 2, 3],), 6)]),
    ("find the largest element in an array", [(([3, 9, 2],), 9)]),
    ("compute the mean of a list of numbers", [(([2, 4, 6],), 4)]),
    ("keep only the numbers greater than 10 from a list", [(([5, 12, 10, 30],), [12, 30])]),
    ("square every number in a list", [(([1, 2, 3],), [1, 4, 9])]),
    ("sort a list from largest to smallest", [(([3, 1, 2],), [3, 2, 1])]),
    ("reverse a string", [(("abc",), "cba")]),
    ("convert a string to capital letters", [(("Hi there",), "HI THERE")]),
    ("count how many times a value appears in a list", [(([1, 2, 1, 1], 1), 3)]),
]

HELDOUT = [
    ("return the sum of the odd numbers in a list", [(([1, 2, 3],), 4)]),
    ("count the negative numbers in a list", [(([-1, 2, -3],), 2)]),
    ("multiply each number in a list by 5", [(([1, 2],), [5, 10])]),
    ("check whether a list has more than 3 items", [(([1, 2, 3, 4],), True), (([1],), False)]),
    ("return the smallest even number in a list", [(([5, 4, 2, 7],), 2)]),
    ("is the product of two numbers greater than 50?", [((5, 11), True), ((2, 3), False)]),
    ("return the squares of the numbers from 1 to n", [((3,), [1, 4, 9])]),
    ("join a text with its reverse", [(("ab",), "abba")]),
    ("find the largest number in a list after removing the negatives", [(([-10, 3, 7],), 7)]),
    ("check whether a number divides evenly by 3", [((9,), True), ((10,), False)]),
]

# written after experiment 9 was tuned on all three sets above, and run once, with no changes after
FRESH = [
    ("return the product of the numbers in a list", [(([1, 2, 3, 4],), 24)]),
    ("count how many even numbers are in a list", [(([1, 2, 4],), 2)]),
    ("return the average of two numbers", [((2, 4), 3)]),
    ("check whether a list contains the number 7", [(([1, 7],), True), (([1, 2],), False)]),
    ("return the largest number in a list that is less than 50", [(([10, 60, 40],), 40)]),
    ("subtract the smallest number in a list from every item", [(([3, 5, 9],), [0, 2, 6])]),
    ("check if any number in a list is divisible by 5", [(([3, 10],), True), (([3, 4],), False)]),
    ("make a word lowercase and reverse it", [(("AbC",), "cba")]),
    ("return the cube of a number", [((3,), 27)]),
    ("count the characters in a text", [(("hello",), 5)]),
    ("return the absolute difference between two numbers", [((3, 8), 5), ((8, 3), 5)]),
    ("return the sum of the numbers in a list that are at least 10", [(([5, 10, 20],), 30)]),
    ("check whether every number in a list is even", [(([2, 4],), True), (([2, 3],), False)]),
    ("double every number in a list and then sort the result", [(([3, 1],), [2, 6])]),
    ("how many numbers in a list are between 1 and 9", [(([0, 5, 12, 3],), 2)]),
]

SETS = {"combined": COMBINED, "basic": BASIC, "heldout": HELDOUT, "fresh": FRESH}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", choices=list(SETS), default="combined")
    ap.add_argument("-k", help="only cases whose request contains this text")
    ap.add_argument("--method", choices=["compose", "plan", "assemble"], default="compose",
                    help="compose: experiment 7 (frame by frame); plan: experiment 8 (jevos detects, code plans); "
                         "assemble: experiment 9 (jevos detects, code assembles by types)")
    ap.add_argument("-v", "--verbose", action="store_true", help="show detection answers and warnings")
    ap.add_argument("--url", default="http://127.0.0.1:8017")
    args = ap.parse_args()
    gen = {"compose": Composer, "plan": Planner, "assemble": Assembler}[args.method](Jevos(args.url))
    results, times = [], []
    for request, tests in SETS[args.set]:
        if args.k and args.k not in request:
            continue
        try:
            r = gen.generate(request)
            code, secs, reqs = r.code, r.seconds, r.requests
            ok, why = run_tests(code, tests)
        except Exception as e:
            code, secs, reqs, ok, why = "", 0.0, 0, False, f"generation failed: {e}"
        times.append(secs)
        results.append(ok)
        body = code.strip().splitlines()[-1].strip() if code else ""
        print(f"{'PASS' if ok else 'FAIL'}  {secs:5.2f}s {reqs:2}req  {request:60} {body}"
              + (f"\n        {why}" if why else ""), flush=True)
        if args.verbose and code:
            for line in getattr(r, "log", []) + [f"warning: {w}" for w in getattr(r, "warnings", [])]:
                print("        " + line)
    n = len(results)
    times.sort()
    print(f"\npassed {sum(results)}/{n} ({100 * sum(results) / n:.0f}%)   median {statistics.median(times):.2f}s"
          f"   p90 {times[int(0.9 * (n - 1))]:.2f}s   max {times[-1]:.2f}s")


if __name__ == "__main__":
    main()
