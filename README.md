# agent-patterns-lab

Small experiments with agent workflow patterns, tested here before any of them
moves into Tudomy.

## Parallelization

**Question:** when an interview is graded, does one LLM call per topic, all
running at the same time, land closer to a human's scores than one call that
grades every topic?

- **Baseline:** one call grades all topics. A strong widgets answer might lift a
  weak async score.
- **Parallel:** one call per topic with `asyncio.gather`. If one fails, the
  others are kept and that topic is marked `failed`.

Both use the same rubric (Tudomy's), model and settings. Only the number of
topics per call differs.

**Decision rule:** if parallel isn't clearly closer, keep the single prompt.
It's simpler and cheaper: parallel sends the whole transcript once per topic.

## Setup

Needs [uv](https://docs.astral.sh/uv/), which plays the role of Composer or pub:
it installs Python, creates `.venv` and installs the locked dependencies.

```bash
uv sync
cp .env.example .env
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
```

## Use

```bash
uv run pytest                                                                  # fake LLM, free
uv run python -m parallelization.score evals/transcripts/bloc_dont_know.json   # add --method baseline
uv run python -m evals.compare                                                 # the experiment
```

Scorecards are saved in `results/`, which git ignores.

## Adding a transcript

1. Save it as `evals/transcripts/<name>.json`, in the shape of
   `bloc_dont_know.json` (the same as Tudomy's eval fixtures).
2. Add `<name>` to `evals/human_scores.json` with a score for each topic: 1-5,
   or `"not_covered"` if the interview never reached it. `null` means not scored
   yet, and `compare` skips that transcript.

Write your scores **before** looking at the model's, or they will pull yours
towards them. The rubric is in `parallelization/prompts.py`.

## Reading the comparison

- **Average distance** is how many points a method is from your score on average;
  0 is perfect. Only topics that you and both methods scored count.
- **Topics where it was closer** shows whether a gap comes from many topics or
  from one outlier.
- Model scores vary between runs. Run it two or three times: a difference that
  changes sides isn't a difference.

## Layout

| File | What it is |
|---|---|
| `shared/llm.py` | The only file that knows about Anthropic; also limits simultaneous calls |
| `parallelization/entities.py` | Domain objects, with no JSON knowledge |
| `parallelization/models.py` | Pydantic DTOs for files and LLM replies, mapped to entities |
| `parallelization/prompts.py` | Rubric and both prompts |
| `parallelization/score.py` | Both methods and the command line |
| `evals/compare.py` | Baseline vs parallel vs human |

## Python notes for a Flutter/Laravel developer

- **`python -m evals.compare`** runs a module by its import path from the project
  root. `python evals/compare.py` would fail to find `shared`.
- **`__init__.py`** (empty) marks a folder as an importable package.
- **Coroutines are lazy.** Calling an `async` function does nothing until it's
  awaited, unlike a Dart `Future`. `asyncio.gather` is `Future.wait`.
- **`asyncio.Semaphore(5)`** lets five calls through at a time. `async with`
  takes a slot and gives it back even if the call throws.
- **Type hints aren't checked at runtime.** Pydantic is what validates, so it
  sits wherever data comes in: files and LLM replies.
- **`Protocol`** is an interface matched by shape, with no `implements`. That's
  why the tests' `FakeLLM` just works.
- **`def ask[T: BaseModel](..., reply_type: type[T]) -> T`** is a generic method,
  like Dart's `Future<T> ask<T extends BaseModel>()`. Python forgets `T` at
  runtime, so the class is also passed as an argument.
