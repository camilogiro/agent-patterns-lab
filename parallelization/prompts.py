"""The rubric and the two prompts.

Both prompts share every rule and differ only in how many topics they ask for,
so a difference in scores comes from the pattern and not from the wording.

The rubric text is copied from Tudomy (interview_webhook/rubric.ts, version 5),
without the parts that write feedback for the user.
"""

from parallelization.entities import Transcript

INTRO = (
    "You grade a transcript of a spoken mock technical interview between an AI "
    "interviewer and a software engineer practicing explaining technical "
    "concepts out loud."
)

RULES = """\
Grade technical substance only. Ignore grammar, accent, filler words, false \
starts, and non-native phrasing entirely. A correct idea expressed in broken \
English scores exactly the same as one expressed fluently.

The interviewer works through the topics in order and asks at most two \
questions per topic, so an answer may be spread over two exchanges. Judge \
everything the candidate said about a topic together.

A topic is covered when the interviewer asked about it and the candidate \
responded, including with a wrong answer, a partial one, or an honest "I don't \
know" (which scores 1). It is not covered only when the interview never reached \
it or ended before the candidate could respond; its score is then null.

Rubric:
5 - Explained it correctly and completely, with a concrete example or scenario; interview-ready.
4 - Correct and clear, with minor gaps or no concrete example.
3 - Broadly correct, but vague or missing an important part.
2 - Partially correct, or mostly definition-recitation with a real misunderstanding.
1 - Incorrect, or barely addressed when asked."""


def one_topic_prompt(topics: list[str], index: int) -> str:
    """Parallel: grade a single topic. The full list shows where it starts and ends."""
    task = (
        f"Grade only topic {index + 1}: {topics[index]}. Ignore what the "
        "candidate said about any other topic."
    )
    return _build(topics, task)


def all_topics_prompt(topics: list[str]) -> str:
    """Baseline: grade every topic in one reply."""
    return _build(topics, "Grade every topic. Return exactly one entry per topic, in the same order.")


def transcript_text(transcript: Transcript) -> str:
    lines = "\n".join(f"{turn.role}: {turn.text}" for turn in transcript.turns)
    return f"<transcript>\n{lines}\n</transcript>"


def _build(topics: list[str], task: str) -> str:
    numbered = "\n".join(f"{number}. {topic}" for number, topic in enumerate(topics, start=1))
    return f"{INTRO}\n\n{RULES}\n\nThe interview's topics, in order:\n{numbered}\n\n{task}"
