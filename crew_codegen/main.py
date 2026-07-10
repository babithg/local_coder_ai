"""CLI entry point and the deterministic programmer -> reviewer feedback loop.

Usage:
    python -m crew_codegen "write a script that ..."
    python -m crew_codegen            # prompts interactively
"""

import argparse
import json
import logging
import re
import time
from pathlib import Path
from typing import Callable

from crewai import Agent, Crew, Process
from pydantic import ValidationError

from .agents import build_programmer_agent, build_reviewer_agent
from .config import get_settings
from .listener import TokenStreamListener
from .llm import health_check, make_llm
from .tasks import ReviewResult, build_code_task, build_review_task

logger = logging.getLogger("crew_codegen")

OUTPUT_DIR = Path("output")

FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def strip_code_fences(text: str) -> str:
    """Extract code from a fenced block; fall back to removing stray fences."""
    match = FENCE_RE.search(text)
    if match:
        return match.group(1).strip() + "\n"
    lines = [line for line in text.splitlines() if not line.strip().startswith("```")]
    return "\n".join(lines).strip() + "\n"


def run_single_task(agent: Agent, task, listener: TokenStreamListener):
    """Run one agent/one task as its own sequential crew (deterministic)."""
    listener.reset()
    crew = Crew(agents=[agent], tasks=[task], process=Process.sequential, verbose=False)
    start = time.perf_counter()
    result = crew.kickoff()
    logger.info("Crew kickoff finished in %.1fs", time.perf_counter() - start)
    return result


def parse_review(result) -> ReviewResult:
    """Parse a review crew output into a ReviewResult (raises on failure)."""
    pydantic_out = getattr(result, "pydantic", None)
    if isinstance(pydantic_out, ReviewResult):
        return pydantic_out
    raw = getattr(result, "raw", None) or str(result)
    raw = raw.strip()
    fence = re.search(r"```(?:json)?\s*\n(.*?)```", raw, re.DOTALL | re.IGNORECASE)
    if fence:
        raw = fence.group(1).strip()
    start, end = raw.find("{"), raw.rfind("}")
    if start == -1 or end == -1:
        raise ValueError(f"no JSON object found in reviewer output: {raw[:200]!r}")
    return ReviewResult.model_validate(json.loads(raw[start : end + 1]))


def run_review(
    reviewer: Agent,
    requirement: str,
    code: str,
    listener: TokenStreamListener,
) -> ReviewResult:
    """Run the review task; retry once on invalid JSON, then fail to grade=0."""
    for attempt, extra in enumerate(("", "Respond with valid JSON only.")):
        task = build_review_task(reviewer, requirement, code, extra_instruction=extra)
        result = run_single_task(reviewer, task, listener)
        try:
            review = parse_review(result)
        except (ValueError, ValidationError, json.JSONDecodeError) as exc:
            logger.warning("Review parse failed (attempt %d): %s", attempt + 1, exc)
            continue
        # A small local model sometimes contradicts itself; the grade is the
        # source of truth for pass/fail.
        review.passed = review.grade >= get_settings().pass_grade
        return review
    return ReviewResult(
        grade=0, passed=False, issues=["invalid reviewer output"], suggestions=[]
    )


# One listener for the process lifetime: the CrewAI event bus is global, so a
# listener per generate() call would stack duplicate handlers across web runs.
_listener: TokenStreamListener | None = None


def _get_listener() -> TokenStreamListener:
    global _listener
    if _listener is None:
        _listener = TokenStreamListener({})
    return _listener


def generate(
    requirement: str,
    on_event: Callable[..., None] | None = None,
) -> list[dict]:
    """Run the program -> review loop and return the iteration history.

    on_event, if given, is called with keyword args (phase, iteration, entry)
    as the loop progresses: phase is "programming", "reviewing" or "reviewed";
    entry is the finished iteration's history dict (only for "reviewed").
    """
    notify = on_event or (lambda **kwargs: None)
    settings = get_settings()
    llm = make_llm()
    programmer = build_programmer_agent(llm)
    reviewer = build_reviewer_agent(llm)
    listener = _get_listener()
    listener.agent_names.update(
        {str(programmer.id): "programmer", str(reviewer.id): "reviewer"}
    )

    history: list[dict] = []
    previous_code: str | None = None
    feedback: ReviewResult | None = None

    for iteration in range(1, settings.max_iterations + 1):
        logger.info("--- Iteration %d/%d ---", iteration, settings.max_iterations)

        notify(phase="programming", iteration=iteration)
        code_task = build_code_task(programmer, requirement, previous_code, feedback)
        code_result = run_single_task(programmer, code_task, listener)
        code = strip_code_fences(
            getattr(code_result, "raw", None) or str(code_result)
        )

        notify(phase="reviewing", iteration=iteration)
        review = run_review(reviewer, requirement, code, listener)
        logger.info(
            "Iteration %d review: grade=%d pass=%s issues=%d",
            iteration, review.grade, review.passed, len(review.issues),
        )

        entry = {
            "iteration": iteration,
            "code": code,
            "grade": review.grade,
            "pass": review.passed,
            "issues": review.issues,
            "suggestions": review.suggestions,
        }
        history.append(entry)
        notify(phase="reviewed", iteration=iteration, entry=entry)
        if review.passed:
            break
        previous_code, feedback = code, review

    logger.info("Finished after %d iteration(s)", len(history))
    return history


def save_outputs(history: list[dict]) -> None:
    """Write the last iteration's code and the full history to ./output."""
    OUTPUT_DIR.mkdir(exist_ok=True)
    accepted_code = history[-1]["code"] if history else ""
    (OUTPUT_DIR / "solution.py").write_text(accepted_code, encoding="utf-8")
    (OUTPUT_DIR / "review_history.json").write_text(
        json.dumps(history, indent=2), encoding="utf-8"
    )


def run_loop(requirement: str) -> None:
    history = generate(requirement)
    save_outputs(history)

    print("\n\n=== Summary ===")
    print(f"{'Iteration':>9} | {'Grade':>5} | Result")
    print("-" * 30)
    for entry in history:
        result = "PASS" if entry["pass"] else "FAIL"
        print(f"{entry['iteration']:>9} | {entry['grade']:>5} | {result}")
    print(f"\nFinal code:     {OUTPUT_DIR / 'solution.py'}")
    print(f"Review history: {OUTPUT_DIR / 'review_history.json'}")


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(
        prog="crew_codegen",
        description="Generate reviewed Python code with a local LLM.",
    )
    parser.add_argument(
        "requirement",
        nargs="?",
        help="Natural-language requirement (prompted interactively if omitted)",
    )
    args = parser.parse_args()

    requirement = args.requirement or input("Requirement: ").strip()
    if not requirement:
        parser.error("a non-empty requirement is required")

    health_check()
    run_loop(requirement)


if __name__ == "__main__":
    main()
