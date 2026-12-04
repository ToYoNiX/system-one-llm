"""Minimal client for a local jevos server (POST /v1/systemone), standard library only."""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass

MAX_OPTIONS = 26  # the server's MAX_CHOICE_OPTIONS


@dataclass
class ChoiceAnswer:
    choice: str
    probabilities: dict[str, float]
    confidence: float


class JevosError(RuntimeError):
    pass


class Jevos:
    def __init__(self, url: str = "http://127.0.0.1:8017", timeout: float = 120.0):
        self.url = url.rstrip("/")
        self.timeout = timeout

    def _post(self, body: dict) -> dict:
        req = urllib.request.Request(
            self.url + "/v1/systemone",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read())
        except urllib.error.HTTPError as e:
            raise JevosError(f"HTTP {e.code}: {e.read().decode(errors='replace')}") from None

    def health(self) -> dict:
        with urllib.request.urlopen(self.url + "/health", timeout=self.timeout) as resp:
            return json.loads(resp.read())

    def choices(self, state, questions: dict[str, tuple[str, dict[str, str | None]]]) -> dict[str, ChoiceAnswer]:
        """Ask several choice questions about one state in one request.

        questions: {question_id: (instructions, {option_key: description_or_None})}
        """
        body = {
            "model": "jev-latest",
            "state": state,
            "questions": {
                qid: {"type": "choice", "instructions": ins, "criteria": opts}
                for qid, (ins, opts) in questions.items()
            },
        }
        answers = self._post(body)["answers"]
        return {
            qid: ChoiceAnswer(a["choice"], a["probabilities"], a["confidence"])
            for qid, a in answers.items()
        }
