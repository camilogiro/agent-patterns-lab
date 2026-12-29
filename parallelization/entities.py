"""The domain: plain objects that know nothing about JSON or the LLM.

`@dataclass(frozen=True)` writes the constructor and == for you and makes the
object immutable, like a Dart class with final fields and a const constructor.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Turn:
    role: str  # "agent" (Domy) or "user" (the candidate)
    text: str


@dataclass(frozen=True)
class Transcript:
    name: str
    topics: list[str]
    turns: list[Turn]


@dataclass(frozen=True)
class TopicScore:
    topic: str
    score: int | None  # 1-5, or None when the interview never reached the topic
    reason: str
    evidence: list[str]


@dataclass(frozen=True)
class TopicFailure:
    topic: str
    error: str


type TopicResult = TopicScore | TopicFailure


@dataclass(frozen=True)
class Scorecard:
    transcript: str
    method: str
    model: str
    seconds: float
    results: list[TopicResult]  # one per topic, in the transcript's order
