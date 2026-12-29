"""The data layer: Pydantic models for every JSON shape, mapped to entities.

Pydantic checks types at runtime, which plain Python type hints don't. The LLM
reply models have a second job: the SDK turns them into the JSON schema the
model must follow, so their field descriptions are part of the prompt.
"""

from typing import Literal, Self

from pydantic import BaseModel, Field

from parallelization.entities import (
    Scorecard,
    TopicFailure,
    TopicResult,
    TopicScore,
    Transcript,
    Turn,
)

# --- Transcript file (same shape as Tudomy's eval fixtures) ---


class TurnModel(BaseModel):
    role: Literal["agent", "user"]
    message: str | None  # ElevenLabs sends null for turns without speech


class TranscriptModel(BaseModel):
    concept_titles: list[str] = Field(min_length=1)
    transcript: list[TurnModel]

    def to_entity(self, name: str) -> Transcript:
        return Transcript(
            name=name,
            topics=self.concept_titles,
            turns=[Turn(turn.role, turn.message) for turn in self.transcript if turn.message],
        )


# --- LLM replies ---


class TopicGradeReply(BaseModel):
    # The model writes fields in this order, so the score comes last: it is then
    # based on the evidence and the reason, not justified after the fact.
    evidence: list[str] = Field(
        description="Short exact quotes of the candidate's words about this topic. Empty if there are none."
    )
    reason: str = Field(description="One or two sentences on why the evidence earns this score.")
    # Literal rather than int with a range: it becomes an enum in the schema, so
    # the API itself can't return a 6.
    score: Literal[1, 2, 3, 4, 5] | None = Field(
        description="1-5 per the rubric. Null only if the topic was not covered."
    )

    def to_entity(self, topic: str) -> TopicScore:
        return TopicScore(topic, self.score, self.reason, self.evidence)


class NumberedTopicGradeReply(TopicGradeReply):
    topic_number: int = Field(description="The topic's number in the list.")


class AllTopicsReply(BaseModel):
    grades: list[NumberedTopicGradeReply]


# --- Scorecard file ---


class TopicResultModel(BaseModel):
    topic: str
    status: Literal["scored", "not_covered", "failed"]
    score: int | None = None
    reason: str | None = None
    evidence: list[str] = []
    error: str | None = None

    @classmethod
    def from_entity(cls, result: TopicResult) -> Self:
        match result:
            case TopicScore(topic, score, reason, evidence):
                status = "not_covered" if score is None else "scored"
                return cls(topic=topic, status=status, score=score, reason=reason, evidence=evidence)
            case TopicFailure(topic, error):
                return cls(topic=topic, status="failed", error=error)


class ScorecardModel(BaseModel):
    transcript: str
    method: str
    model: str
    seconds: float
    topics: list[TopicResultModel]

    @classmethod
    def from_entity(cls, scorecard: Scorecard) -> Self:
        return cls(
            transcript=scorecard.transcript,
            method=scorecard.method,
            model=scorecard.model,
            seconds=round(scorecard.seconds, 2),
            topics=[TopicResultModel.from_entity(result) for result in scorecard.results],
        )
