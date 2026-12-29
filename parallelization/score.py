"""Score one interview transcript.

    uv run python -m parallelization.score evals/transcripts/bloc_dont_know.json
"""

import argparse
import asyncio
import time
from pathlib import Path

from dotenv import load_dotenv

from parallelization.entities import Scorecard, TopicFailure, TopicResult, TopicScore, Transcript
from parallelization.models import AllTopicsReply, ScorecardModel, TopicGradeReply, TranscriptModel
from parallelization.prompts import all_topics_prompt, one_topic_prompt, transcript_text
from shared.llm import LLM, AnthropicLLM, LLMError

RESULTS_DIR = Path("results")


async def score_parallel(llm: LLM, transcript: Transcript) -> Scorecard:
    """The pattern: one call per topic, all running at the same time."""
    started = time.perf_counter()
    # Calling an async function only creates a coroutine; unlike a Dart Future,
    # it doesn't start until something awaits it. gather (Python's Future.wait)
    # starts them all and returns the results in the order they were passed.
    # The * spreads the generator into separate arguments.
    results = await asyncio.gather(
        *(_score_topic(llm, transcript, index) for index in range(len(transcript.topics)))
    )
    return _scorecard("parallel", llm, transcript, started, results)


async def _score_topic(llm: LLM, transcript: Transcript, index: int) -> TopicResult:
    topic = transcript.topics[index]
    # Caught here, inside each task, so one failed topic can't cancel the rest.
    # Only LLMError: a bug in our own code should still crash loudly.
    try:
        reply = await llm.ask(
            one_topic_prompt(transcript.topics, index), transcript_text(transcript), TopicGradeReply
        )
    except LLMError as error:
        return TopicFailure(topic, str(error))
    return reply.to_entity(topic)


async def score_baseline(llm: LLM, transcript: Transcript) -> Scorecard:
    """The comparison: a single call that grades every topic."""
    started = time.perf_counter()
    try:
        reply = await llm.ask(
            all_topics_prompt(transcript.topics), transcript_text(transcript), AllTopicsReply
        )
    except LLMError as error:
        results = [TopicFailure(topic, str(error)) for topic in transcript.topics]
    else:
        grades = {grade.topic_number: grade for grade in reply.grades}
        results = [
            grades[number].to_entity(topic)
            if number in grades
            else TopicFailure(topic, "missing from the reply")
            for number, topic in enumerate(transcript.topics, start=1)
        ]
    return _scorecard("baseline", llm, transcript, started, results)


def _scorecard(
    method: str, llm: LLM, transcript: Transcript, started: float, results: list[TopicResult]
) -> Scorecard:
    seconds = time.perf_counter() - started
    return Scorecard(transcript.name, method, llm.model, seconds, results)


METHODS = {"parallel": score_parallel, "baseline": score_baseline}


def load_transcript(path: Path) -> Transcript:
    return TranscriptModel.model_validate_json(path.read_text()).to_entity(name=path.stem)


def save_scorecard(scorecard: Scorecard, folder: Path = RESULTS_DIR) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{scorecard.transcript}.{scorecard.method}.json"
    path.write_text(ScorecardModel.from_entity(scorecard).model_dump_json(indent=2) + "\n")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Score one interview transcript.")
    parser.add_argument("transcript", type=Path)
    parser.add_argument("--method", choices=METHODS, default="parallel")
    args = parser.parse_args()

    load_dotenv()  # copies .env into the environment variables
    transcript = load_transcript(args.transcript)
    # asyncio.run starts the event loop. Dart always has one running; Python doesn't.
    scorecard = asyncio.run(METHODS[args.method](AnthropicLLM(), transcript))

    for result in scorecard.results:
        match result:
            case TopicScore(topic, score, reason):
                print(f"{score or '-'}  {topic}: {reason}")
            case TopicFailure(topic, error):
                print(f"!  {topic}: FAILED, {error}")
    print(f"\n{scorecard.seconds:.1f}s, saved to {save_scorecard(scorecard)}")


# True only when this file is the one being run, not when it is imported.
if __name__ == "__main__":
    main()
