"""Everything here runs on a fake LLM: no API key, no network."""

import asyncio
import json

from evals.compare import Graded, missing_scores, summarize
from parallelization.entities import Scorecard, TopicFailure, TopicScore, Transcript, Turn
from parallelization.models import AllTopicsReply, TopicGradeReply, TranscriptModel
from parallelization.score import save_scorecard, score_baseline, score_parallel
from shared.llm import LLMError

TOPICS = ["Widgets", "Async", "State"]
TRANSCRIPT = Transcript("demo", TOPICS, [Turn("agent", "What is a widget?"), Turn("user", "UI.")])


class FakeLLM:
    """Answers from a dict of topic number -> score. An LLMError value is raised."""

    model = "fake"

    def __init__(self, scores: dict[int, int | None | LLMError]) -> None:
        self.scores = scores
        self.running = 0
        self.most_running = 0

    async def ask(self, system, user, reply_type):
        self.running += 1
        self.most_running = max(self.most_running, self.running)
        await asyncio.sleep(0)  # let the other calls start, as a real one would
        self.running -= 1

        if reply_type is AllTopicsReply:
            return AllTopicsReply(
                grades=[
                    {"topic_number": number, "score": score, "reason": "r", "evidence": []}
                    for number, score in self.scores.items()
                ]
            )
        number = next(n for n in self.scores if f"Grade only topic {n}:" in system)
        answer = self.scores[number]
        if isinstance(answer, LLMError):
            raise answer
        return TopicGradeReply(score=answer, reason="r", evidence=["UI."])


def scores(scorecard: Scorecard) -> list[int | None | str]:
    return ["failed" if isinstance(r, TopicFailure) else r.score for r in scorecard.results]


# pytest runs every function named test_*, and a plain assert is the matcher.


def test_parallel_scores_every_topic_at_the_same_time():
    llm = FakeLLM({1: 5, 2: 2, 3: None})
    scorecard = asyncio.run(score_parallel(llm, TRANSCRIPT))
    assert [r.topic for r in scorecard.results] == TOPICS
    assert scores(scorecard) == [5, 2, None]
    assert llm.most_running == 3


def test_parallel_keeps_the_other_topics_when_one_fails():
    llm = FakeLLM({1: 5, 2: LLMError("timed out"), 3: 4})
    scorecard = asyncio.run(score_parallel(llm, TRANSCRIPT))
    assert scores(scorecard) == [5, "failed", 4]
    assert scorecard.results[1] == TopicFailure("Async", "timed out")


def test_baseline_matches_grades_by_number_and_marks_missing_topics():
    llm = FakeLLM({3: 4, 1: 5})
    scorecard = asyncio.run(score_baseline(llm, TRANSCRIPT))
    assert scores(scorecard) == [5, "failed", 4]
    assert llm.most_running == 1


def test_scorecard_is_saved_as_json(tmp_path):  # pytest passes in a temp folder
    results = [TopicScore("Widgets", 5, "Good", ["UI."]), TopicFailure("Async", "timed out")]
    path = save_scorecard(Scorecard("demo", "parallel", "fake", 1.234, results), tmp_path)
    saved = json.loads(path.read_text())
    assert saved["seconds"] == 1.23
    assert [topic["status"] for topic in saved["topics"]] == ["scored", "failed"]
    assert saved["topics"][0]["evidence"] == ["UI."]


def test_transcript_drops_turns_without_speech():
    model = TranscriptModel.model_validate(
        {
            "concept_titles": ["Widgets"],
            "transcript": [{"role": "user", "message": "UI."}, {"role": "agent", "message": None}],
        }
    )
    assert model.to_entity("demo").turns == [Turn("user", "UI.")]


def test_missing_scores_lists_topics_without_a_human_score():
    assert missing_scores(TRANSCRIPT, {"Widgets": 3, "Async": None}) == ["Async", "State"]


def card(method: str, seconds: float, *values: int | None | str) -> Scorecard:
    results = [
        TopicFailure(topic, "x") if value == "failed" else TopicScore(topic, value, "r", [])
        for topic, value in zip(TOPICS, values)
    ]
    return Scorecard("demo", method, "fake", seconds, results)


def test_summary_measures_distance_from_the_human_scores():
    human = {"Widgets": 5, "Async": 2, "State": 3}
    graded = Graded(human, card("baseline", 4, 5, 4, 4), card("parallel", 2, 4, 2, 3))
    summary = summarize([graded])
    assert summary.topics_compared == 3
    assert summary.baseline_distance == 1  # (0 + 2 + 1) / 3
    assert summary.parallel_distance == 1 / 3  # (1 + 0 + 0) / 3
    assert (summary.baseline_closer, summary.parallel_closer) == (1, 2)
    assert (summary.baseline_seconds, summary.parallel_seconds) == (4, 2)


def test_summary_compares_only_topics_that_everyone_scored():
    human = {"Widgets": 5, "Async": 2, "State": "not_covered"}
    graded = Graded(human, card("baseline", 1, 5, 4, 1), card("parallel", 1, 5, "failed", None))
    summary = summarize([graded])
    assert summary.topics_compared == 1
    assert summary.parallel_failures == 1
    assert (summary.baseline_coverage_errors, summary.parallel_coverage_errors) == (1, 0)
