"""Compare the baseline and parallel scores with the human ones.

    uv run python -m evals.compare

Only transcripts with every human score filled in are graded, so an unfinished
one never costs an LLM call.
"""

import asyncio
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Literal

from dotenv import load_dotenv
from pydantic import TypeAdapter

from parallelization.entities import Scorecard, TopicFailure, TopicScore, Transcript
from parallelization.score import load_transcript, save_scorecard, score_baseline, score_parallel
from shared.llm import LLM, AnthropicLLM

TRANSCRIPTS_DIR = Path("evals/transcripts")
HUMAN_SCORES_FILE = Path("evals/human_scores.json")
TARGET_TRANSCRIPTS = 10

type HumanScore = Literal[1, 2, 3, 4, 5, "not_covered"]
# transcript name -> topic -> score. null means not scored yet.
type HumanScores = dict[str, dict[str, HumanScore | None]]


@dataclass(frozen=True)
class Graded:
    """One transcript, graded by all three."""

    human: dict[str, HumanScore]
    baseline: Scorecard
    parallel: Scorecard


@dataclass(frozen=True)
class Summary:
    topics_compared: int
    baseline_distance: float | None  # None when there was nothing to compare
    parallel_distance: float | None
    baseline_closer: int
    parallel_closer: int
    baseline_seconds: float
    parallel_seconds: float
    baseline_failures: int
    parallel_failures: int
    baseline_coverage_errors: int
    parallel_coverage_errors: int


def missing_scores(transcript: Transcript, human: dict[str, HumanScore | None]) -> list[str]:
    return [topic for topic in transcript.topics if human.get(topic) is None]


def summarize(graded: list[Graded]) -> Summary:
    # A topic counts only when all three gave it a number. Otherwise a method
    # could look better just by failing on the hard topics.
    pairs = []
    for item in graded:
        for ours, base, par in zip(
            item.human.values(), item.baseline.results, item.parallel.results, strict=True
        ):
            match ours, base, par:
                case int(), TopicScore(score=int(b)), TopicScore(score=int(p)):
                    pairs.append((abs(b - ours), abs(p - ours)))

    return Summary(
        topics_compared=len(pairs),
        baseline_distance=mean(b for b, _ in pairs) if pairs else None,
        parallel_distance=mean(p for _, p in pairs) if pairs else None,
        baseline_closer=sum(b < p for b, p in pairs),
        parallel_closer=sum(p < b for b, p in pairs),
        baseline_seconds=mean(item.baseline.seconds for item in graded),
        parallel_seconds=mean(item.parallel.seconds for item in graded),
        baseline_failures=sum(_failures(item.baseline) for item in graded),
        parallel_failures=sum(_failures(item.parallel) for item in graded),
        baseline_coverage_errors=sum(_coverage_errors(item.human, item.baseline) for item in graded),
        parallel_coverage_errors=sum(_coverage_errors(item.human, item.parallel) for item in graded),
    )


def _failures(scorecard: Scorecard) -> int:
    return sum(isinstance(result, TopicFailure) for result in scorecard.results)


def _coverage_errors(human: dict[str, HumanScore], scorecard: Scorecard) -> int:
    """Topics where the method and the human disagree on whether it was covered."""
    return sum(
        isinstance(result, TopicScore) and (result.score is None) != (ours == "not_covered")
        for ours, result in zip(human.values(), scorecard.results, strict=True)
    )


def load_scored() -> list[tuple[Transcript, dict[str, HumanScore]]]:
    """The transcripts with every human score, in the transcript's topic order."""
    human_scores = TypeAdapter(HumanScores).validate_json(HUMAN_SCORES_FILE.read_text())
    scored = []
    for path in sorted(TRANSCRIPTS_DIR.glob("*.json")):
        transcript = load_transcript(path)
        human = human_scores.get(transcript.name, {})
        if missing := missing_scores(transcript, human):
            print(f"Skipping {transcript.name}: no human score for {', '.join(missing)}")
        else:
            scored.append((transcript, {topic: human[topic] for topic in transcript.topics}))
    return scored


async def grade(llm: LLM, scored: list[tuple[Transcript, dict[str, HumanScore]]]) -> list[Graded]:
    graded = []
    for transcript, human in scored:
        print(f"Grading {transcript.name}...")
        # One after the other, so neither slows the other down while it's timed.
        baseline = await score_baseline(llm, transcript)
        parallel = await score_parallel(llm, transcript)
        save_scorecard(baseline)
        save_scorecard(parallel)
        graded.append(Graded(human, baseline, parallel))
    return graded


def print_summary(summary: Summary) -> None:
    def distance(value: float | None) -> str:
        return "-" if value is None else f"{value:.2f}"

    rows = [
        ("Average distance from human", distance(summary.baseline_distance), distance(summary.parallel_distance)),
        ("Topics where it was closer", summary.baseline_closer, summary.parallel_closer),
        ("Average time per interview", f"{summary.baseline_seconds:.1f}s", f"{summary.parallel_seconds:.1f}s"),
        ("Failed topics", summary.baseline_failures, summary.parallel_failures),
        ("Wrong about coverage", summary.baseline_coverage_errors, summary.parallel_coverage_errors),
    ]
    print(f"\n{'':<30}{'baseline':>10}{'parallel':>10}")
    for label, baseline, parallel in rows:
        print(f"{label:<30}{baseline:>10}{parallel:>10}")
    print(f"\n{summary.topics_compared} topics compared. Scorecards are in results/.")


def main() -> None:
    load_dotenv()
    scored = load_scored()
    print(f"{len(scored)} of {TARGET_TRANSCRIPTS} transcripts have human scores.")
    if scored:
        print_summary(summarize(asyncio.run(grade(AnthropicLLM(), scored))))


if __name__ == "__main__":
    main()
