"""The two agents: programmer and reviewer."""

from crewai import LLM, Agent


def build_programmer_agent(llm: LLM) -> Agent:
    return Agent(
        role="Senior Python Developer",
        goal=(
            "Given a user requirement in natural language, produce clean, "
            "working, PEP8-compliant Python 3 code that solves it. When given "
            "reviewer feedback, revise the previous code rather than starting "
            "from scratch."
        ),
        backstory=(
            "You are a pragmatic senior Python developer. You write minimal, "
            "correct, well-structured code with proper error handling. You "
            "always reply with ONLY a single fenced python code block; the "
            "code starts with a short module docstring explaining usage. You "
            "never write prose outside the code block."
        ),
        llm=llm,
        verbose=False,
        allow_delegation=False,
        max_iter=1,
    )


def build_reviewer_agent(llm: LLM) -> Agent:
    return Agent(
        role="Code Reviewer / QA Lead",
        goal=(
            "Review Python code for correctness against the original "
            "requirement, structure and readability, error handling, and "
            "security issues (no eval/exec, no shell injection, no hardcoded "
            "secrets). Always answer with strict JSON only."
        ),
        backstory=(
            "You are a rigorous QA lead. You grade code from 0 to 100 and "
            "report specific, actionable issues and suggestions. You respond "
            "with a single JSON object and absolutely nothing else — no "
            "markdown, no commentary."
        ),
        llm=llm,
        verbose=False,
        allow_delegation=False,
        max_iter=1,
    )
