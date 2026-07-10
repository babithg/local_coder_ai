# crew_codegen

A two-agent CrewAI application that generates and reviews Python code in an
iterative feedback loop, running **entirely on a local LLM** (Gemma 4 served by
[LiteRT-LM](https://github.com/google-ai-edge/LiteRT-LM)'s OpenAI-compatible
server). No cloud API keys required.

- **programmer_agent** (Senior Python Developer) writes PEP8-compliant code for
  a natural-language requirement, and revises it when the reviewer rejects it.
- **reviewer_agent** (Code Reviewer / QA Lead) grades the code 0–100 and returns
  strict JSON (`grade`, `pass`, `issues`, `suggestions`), enforced with a
  Pydantic schema via `output_pydantic`.

The loop is plain, deterministic Python: program → review → (revise with the
reviewer's issues injected) → … until `pass` is true or `MAX_ITERATIONS` is hit.
The accepted code lands in `output/solution.py` and the full history in
`output/review_history.json`.

## Project layout

```
crew_codegen/
  __init__.py
  __main__.py        # enables `python -m crew_codegen`
  config.py          # settings from env (pydantic-settings)
  llm.py             # LLM factory + /v1/models health check
  agents.py          # programmer + reviewer agents
  tasks.py           # task builders (accept feedback params) + ReviewResult schema
  listener.py        # live token-stream listener (STREAM_VERBOSE=1)
  main.py            # CLI + iterative feedback loop
  webapp.py          # Flask UI (python -m crew_codegen.webapp)
  templates/
    index.html       # single-page UI (polls /api/status)
requirements.txt
README.md
```

## 1. Serve Gemma 4 with LiteRT-LM (RHEL)

```bash
# Install the LiteRT-LM CLI (adjust to your install method / version)
sudo dnf install -y python3.11 python3.11-pip
pip3.11 install litert-lm

# Import the Gemma 4 12B model bundle (.litertlm) so the server can find it
litert-lm import gemma4-12b --path /opt/models/gemma4-12b.litertlm

# Start the OpenAI-compatible server on port 9379
litert-lm serve --model gemma4-12b --host 127.0.0.1 --port 9379
```

> Command names/flags can differ between LiteRT-LM releases — the only hard
> requirement is an OpenAI-compatible endpoint exposing `/v1/models` and
> `/v1/chat/completions` (with streaming) at `http://127.0.0.1:9379/v1`.

Verify it is up:

```bash
curl http://127.0.0.1:9379/v1/models
```

## 2. Install the app (Windows or Linux)

Requires **Python 3.11–3.13** (CrewAI does not yet support 3.14).

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1        # Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## 3. Configure (optional)

All settings come from environment variables (or a `.env` file); defaults match
the LiteRT-LM setup above.

| Variable          | Default                       | Meaning                          |
| ----------------- | ----------------------------- | -------------------------------- |
| `LLM_BASE_URL`    | `http://127.0.0.1:9379/v1`    | OpenAI-compatible base URL       |
| `LLM_MODEL`       | `openai/gemma4-12b`           | Model name (LiteLLM format)      |
| `LLM_API_KEY`     | `local`                       | Dummy key for the local server   |
| `LLM_TEMPERATURE` | `0.0`                         | Sampling temperature             |
| `LLM_MAX_TOKENS`  | `2048`                        | Max tokens per completion        |
| `LLM_TIMEOUT`     | `180`                         | Per-call timeout (seconds)       |
| `MAX_ITERATIONS`  | `3`                           | Max program→review loops         |
| `PASS_GRADE`      | `80`                          | Grade needed to pass review      |
| `STREAM_VERBOSE`  | `0`                           | `1` = print streamed tokens live |
| `WEB_HOST`        | `127.0.0.1`                   | Flask UI bind address            |
| `WEB_PORT`        | `5000`                        | Flask UI port                    |

## 4. Run

```powershell
# Requirement as an argument...
python -m crew_codegen "write a script that reads a CSV file and prints the average of a numeric column given on the command line"

# ...or interactively
python -m crew_codegen

# With live token streaming
$env:STREAM_VERBOSE = "1"    # Linux: export STREAM_VERBOSE=1
python -m crew_codegen "write a fizzbuzz function with type hints"
```

## Web UI

```powershell
python -m crew_codegen.webapp
# then open http://127.0.0.1:5000
```

Enter a requirement, press **Generate code**, and watch the iterations appear
live: each row shows the grade, pass/fail, and the reviewer's notes; the final
code is shown with a copy button and also saved to `output/solution.py`. One
job runs at a time (it is a local single-user tool); reloading the page
re-attaches to a running job.

## Example run (expected output)

```
$ python -m crew_codegen "write a fizzbuzz function with type hints"
2026-07-11 10:02:11 INFO crew_codegen.llm: LiteRT-LM server OK at http://127.0.0.1:9379/v1/models (models: ['gemma4-12b'])
2026-07-11 10:02:11 INFO crew_codegen: --- Iteration 1/3 ---
2026-07-11 10:02:38 INFO crew_codegen: Crew kickoff finished in 27.3s
2026-07-11 10:02:51 INFO crew_codegen: Crew kickoff finished in 12.8s
2026-07-11 10:02:51 INFO crew_codegen: Iteration 1 review: grade=72 pass=False issues=2
2026-07-11 10:02:51 INFO crew_codegen: --- Iteration 2/3 ---
2026-07-11 10:03:15 INFO crew_codegen: Crew kickoff finished in 23.9s
2026-07-11 10:03:27 INFO crew_codegen: Crew kickoff finished in 11.6s
2026-07-11 10:03:27 INFO crew_codegen: Iteration 2 review: grade=88 pass=True issues=0
2026-07-11 10:03:27 INFO crew_codegen: Finished after 2 iteration(s)

=== Summary ===
Iteration | Grade | Result
------------------------------
        1 |    72 | FAIL
        2 |    88 | PASS

Final code:     output\solution.py
Review history: output\review_history.json
```

(With `STREAM_VERBOSE=1` you will additionally see tokens printed live,
prefixed with `[programmer]` / `[reviewer]`.)

## Robustness notes (small local model)

- Reviewer output is parsed via `output_pydantic` first, then a fenced/embedded
  JSON fallback; on failure the review is retried once with "Respond with valid
  JSON only", and a second failure is treated as `grade=0` with issue
  `"invalid reviewer output"`.
- `pass` is recomputed as `grade >= PASS_GRADE`, since small models sometimes
  return contradictory grade/pass pairs.
- Markdown fences are stripped from the programmer's output before saving
  `output/solution.py`.
- `max_tokens` and a per-call `timeout` are set on every LLM call, and a startup
  health check (`GET {base_url}/models`) exits with a clear message if the
  server is down.
