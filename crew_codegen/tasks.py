"""Task builders and the reviewer's output schema."""

from crewai import Agent, Task
from pydantic import BaseModel, ConfigDict, Field, field_validator

from .config import get_settings


class ReviewResult(BaseModel):
    """Schema for the reviewer's JSON output.

    Deliberately lenient where small local models drift: a float grade is
    coerced to int, and a missing "pass" defaults to False — the loop
    recomputes pass from the grade anyway.
    """

    model_config = ConfigDict(populate_by_name=True)

    grade: int = Field(ge=0, le=100)
    passed: bool = Field(default=False, alias="pass")
    issues: list[str] = Field(default_factory=list)
    suggestions: list[str] = Field(default_factory=list)

    @field_validator("grade", mode="before")
    @classmethod
    def _coerce_grade(cls, value):
        if isinstance(value, float):
            return int(round(value))
        return value


def build_code_task(
    agent: Agent,
    requirement: str,
    previous_code: str | None = None,
    feedback: ReviewResult | None = None,
) -> Task:
    """Programming task; injects previous code + reviewer feedback on revisions."""
    description = (
        "Write Python 3 code that satisfies this requirement:\n\n"
        f"{requirement}\n"
    )
    if previous_code and feedback is not None:
        issues = "\n".join(f"- {i}" for i in feedback.issues) or "- (none listed)"
        suggestions = "\n".join(f"- {s}" for s in feedback.suggestions)
        description += (
            "\nThis is a REVISION. Your previous code was reviewed and did not "
            f"pass (grade {feedback.grade}/100). Revise the previous code below "
            "to fix the reviewer's issues; do NOT start from scratch.\n\n"
            f"Previous code:\n```python\n{previous_code}\n```\n\n"
            f"Reviewer issues:\n{issues}\n"
        )
        if suggestions:
            description += f"\nReviewer suggestions:\n{suggestions}\n"
    description += (
        "\nOutput rules: return ONLY one fenced python code block "
        "(```python ... ```). The code must begin with a short docstring "
        "explaining usage. No prose outside the block."
    )
    return Task(
        description=description,
        expected_output=(
            "A single fenced python code block containing complete, "
            "PEP8-compliant Python 3 code with a usage docstring at the top."
        ),
        agent=agent,
    )


def build_review_task(
    agent: Agent,
    requirement: str,
    code: str,
    extra_instruction: str = "",
) -> Task:
    """Review task; output enforced as ReviewResult via output_pydantic."""
    pass_grade = get_settings().pass_grade
    description = (
        "Review the Python code below against the original requirement.\n\n"
        f"Original requirement:\n{requirement}\n\n"
        f"Code to review:\n```python\n{code}\n```\n\n"
        "Evaluate: (a) correctness vs. the requirement, (b) structure and "
        "readability, (c) error handling, (d) security issues (no eval/exec, "
        "no shell injection, no hardcoded secrets).\n\n"
        "Return STRICT JSON only, exactly matching this schema:\n"
        "{\n"
        '  "grade": <int 0-100>,\n'
        f'  "pass": <bool, true if grade >= {pass_grade}>,\n'
        '  "issues": ["specific, actionable problem", ...],\n'
        '  "suggestions": ["improvement", ...]\n'
        "}\n"
        "No markdown fences, no text before or after the JSON object."
    )
    if extra_instruction:
        description += f"\n{extra_instruction}"
    return Task(
        description=description,
        expected_output=(
            'A single JSON object with keys "grade", "pass", "issues", '
            '"suggestions" and nothing else.'
        ),
        agent=agent,
        output_pydantic=ReviewResult,
    )
