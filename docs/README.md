# Experiments

Can a decision model ("System One" model) that only picks among given answers be made to write
answers, like an LLM? Experiments 1–5 try English; experiment 6 switches to Python code, where the
choices are smaller and answers can be checked by running them. Each file below is one experiment: what we tried, how it worked, and what
came out.

The model is **jevos-v5** ([feder-cr/jev](https://github.com/feder-cr/jev)), running locally on the
CPU. It reads a text (`state`) and typed questions, and returns a probability for each allowed
answer, without generating any text.

| # | Experiment | Result |
|---|---|---|
| 1 | [Word-by-word generation](01-word-by-word-generation.md) | Failed: word salad about the topic ("Curves curves curves.") |
| 2 | [Frame filling](02-frame-filling.md) | Works for one sentence ("Parabolic refers to a parabola in geometry.") |
| 3 | [Judging every combination](03-exhaustive-sentence-judging.md) | Too slow, and no better than frame filling |
| 4 | [Frame filling, quick fixes](04-frame-filling-quick-fixes.md) | Partly better: no repeated stems, some nonsense still gets through |
| 5 | [Typed frames and WordNet words](05-typed-frames-wordnet.md) | "Linux is an operating system." Now limited by what jevos knows |
| 6 | [Python code from templates](06-python-templates.md) | 97% / 87% (held out) of requests give code that passes its tests, median 1.2 s |
| 7 | [Frame-by-frame generation](07-frame-by-frame.md) | Failed to combine frames: 9% of requests needing two frames; one frame is fine |
| 8 | [jevos detects, code plans](08-detect-then-plan.md) | Combining works: 68% of requests needing two frames, 1–2 jevos requests, 1.5 s |
| 9 | [Assembly by types](09-assembly-by-types.md) | Better: 10/15 on a fresh set (exp 8: 7/15), 20/22 combined; 2.8 s; strong false yeses get forced in |

## Setup

```bash
# terminal 1: the jevos server (release jevos-v5, unpacked into jev/, which git ignores)
cd jev && ./jev serve            # ready at http://127.0.0.1:8017

# terminal 2
python3 -m system_one_llm.generate "what is the meaning of parabolic?"   # experiment 1
python3 -m system_one_llm.frames   "what is the meaning of parabolic?"   # experiment 2
python3 -m system_one_llm.frames_v2 "what is the meaning of parabolic?"  # experiment 4

nix develop                                                              # WordNet + nltk
python3 -m system_one_llm.typed "what is linux?"                         # experiment 5

python3 -m system_one_llm.codegen "binary search for a target in a sorted array"   # experiment 6
python3 -m system_one_llm.code_eval                                       # experiment 6 test set
python3 -m system_one_llm.compose "return the sum of the even numbers in a list"    # experiment 7
python3 -m system_one_llm.compose_eval                                    # experiment 7 test set
python3 -m system_one_llm.plan "return the sum of the even numbers in a list"       # experiment 8
python3 -m system_one_llm.compose_eval --method plan                      # experiment 8 test set
python3 -m system_one_llm.assemble "return the difference between the largest and smallest numbers in a list"  # experiment 9
python3 -m system_one_llm.compose_eval --method assemble --set fresh      # experiment 9, fresh set
```

Experiments 1–4 and 6–9 need only the Python standard library. Experiment 5 needs WordNet and nltk, from
the flake (`flake.nix`). Timings are from a 12-thread x86-64 Linux machine.

## Facts about jevos that shaped every experiment

- A `choice` question takes **2 to 26 options** (`MAX_CHOICE_OPTIONS` in the server's `wire.cpp`).
- A `choice` is computed as **one yes/no question per option** ("Among the candidates, is it this
  one?"), with the answers rescaled to add up to 1 (`choice.hpp`). Options are judged one by one,
  never against each other.
- One request can ask up to 1024 questions about the same `state`, and the state is read once.
- It was trained to **classify texts** (route a ticket, flag spam, answer yes/no about a text),
  not to write.
