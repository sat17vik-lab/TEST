"""CrewAI review pipeline backed by a local Ollama model."""

from __future__ import annotations

import ast
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass


@dataclass
class Finding:
    line: int
    severity: str
    message: str


@dataclass
class ReviewResult:
    findings: list[Finding]
    style_findings: list[str]
    bug_review: str
    style_review: str
    fixed_code: str
    fix_summary: str
    tests: str
    test_summary: str
    test_output: str
    tests_passed: int
    tests_total: int
    ai_used: bool


def _build_crew(code: str):
    """Create the four-agent sequential CrewAI pipeline using local Ollama."""
    try:
        from crewai import Agent, Crew, LLM, Process, Task
    except ImportError as error:
        raise RuntimeError("Install the project dependencies with `pip install -r requirements.txt` to use CrewAI.") from error

    model_name = os.getenv("OLLAMA_MODEL", "qwen2.5-coder:7b")
    host = os.getenv("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
    llm = LLM(
        model=f"ollama/{model_name}",
        base_url=host,
        temperature=0.1,
        timeout=180,
        max_retries=1,
    )
    bug_finder = Agent(
        role="Bug-Finder Agent",
        goal="Find concrete logic bugs, edge-case failures, and runtime risks without inventing problems.",
        backstory="You are a careful Python reviewer who cites evidence and explains impact.",
        llm=llm, verbose=False, allow_delegation=False, max_iter=1,
    )
    style_linter = Agent(
        role="Style and Lint Agent",
        goal="Identify actionable readability, naming, and Python convention improvements.",
        backstory="You are a pragmatic Python maintainer who favors clear, conventional code.",
        llm=llm, verbose=False, allow_delegation=False, max_iter=1,
    )
    fixer = Agent(
        role="Fixer Agent",
        goal="Correct the confirmed review issues while preserving the program's intended behavior.",
        backstory="You make minimal, explainable repairs and return executable Python code.",
        llm=llm, verbose=False, allow_delegation=False, max_iter=1,
    )
    test_writer = Agent(
        role="Test-Writer Agent",
        goal="Write deterministic assertion tests for normal and edge-case behavior of the corrected code.",
        backstory="You design small Python checks that can run immediately after the implementation.",
        llm=llm, verbose=False, allow_delegation=False, max_iter=1,
    )

    bug_task = Task(
        description=(
            "Review this Python code for correctness, edge cases, and runtime risks. "
            "List only concrete issues with severity and line numbers; otherwise say no issue found.\n\n"
            f"```python\n{code}\n```"
        ),
        expected_output="A concise Markdown bug review with severity and line references.",
        agent=bug_finder,
    )
    style_task = Task(
        description=(
            "Review the submitted Python code for naming, readability, and Python conventions. "
            "Return actionable notes only, or say no notable style issues.\n\n"
            f"```python\n{code}\n```"
        ),
        expected_output="A concise list of actionable style findings.",
        agent=style_linter,
    )
    fix_task = Task(
        description=(
            "Using the original code and the preceding bug and style reviews, return corrected Python code first, "
            "then a line containing SUMMARY: and one concise sentence. Preserve the public function/class names and "
            "signatures. Infer intended behavior from names, docstrings, and usage; prefer correcting a clearly wrong "
            "implementation over renaming the API. Make minimal edits. Do not wrap the answer in markdown fences.\n\n"
            f"Original code:\n```python\n{code}\n```"
        ),
        expected_output="Corrected Python code followed by SUMMARY: and a concise repair explanation.",
        agent=fixer,
        context=[bug_task, style_task],
    )
    test_task = Task(
        description=(
            "Using the corrected code and review context, return only executable Python assert statements, no markdown. "
            "The corrected code will already be defined in the same process. Generate up to five deterministic checks "
            "covering normal and edge cases. Do not import modules or use filesystem, network, subprocess, or system APIs. "
            "If behavior cannot be inferred, return `assert True`.\n\n"
            f"Original code:\n```python\n{code}\n```"
        ),
        expected_output="Executable Python assert statements with no markdown or imports.",
        agent=test_writer,
        context=[fix_task],
    )
    return Crew(
        agents=[bug_finder, style_linter, fixer, test_writer],
        tasks=[bug_task, style_task, fix_task, test_task],
        process=Process.sequential,
        verbose=False,
    )


def _static_review(code: str) -> tuple[list[Finding], list[str]]:
    findings: list[Finding] = []
    style: list[str] = []
    try:
        tree = ast.parse(code)
    except SyntaxError as error:
        return [Finding(error.lineno or 1, "high", f"Syntax error: {error.msg}")], []

    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "eval":
            findings.append(Finding(node.lineno, "high", "eval() executes dynamic input and can create a code-injection risk."))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "open":
            if len(node.args) < 2 and not any(keyword.arg == "mode" for keyword in node.keywords):
                findings.append(Finding(node.lineno, "low", "open() defaults to read mode; specify a mode if you intend to write."))
        if isinstance(node, ast.For) and isinstance(node.iter, ast.Call):
            call = node.iter
            if isinstance(call.func, ast.Name) and call.func.id == "range" and call.args:
                stop = call.args[0]
                if isinstance(stop, ast.BinOp) and isinstance(stop.op, ast.Add) and isinstance(stop.right, ast.Constant) and stop.right.value == 1:
                    findings.append(Finding(node.lineno, "high", "range(... + 1) may iterate one past the valid index when used with sequence indexing."))
        if isinstance(node, ast.FunctionDef) and node.name.startswith("_") and node.name.startswith("__"):
            style.append(f"Line {node.lineno}: dunder names are usually reserved for Python's special methods.")

    for number, line in enumerate(code.splitlines(), 1):
        if len(line) > 88:
            style.append(f"Line {number}: {len(line)} characters; consider splitting this line (PEP 8 recommends 79, 88 is a common formatter limit).")
        if line.rstrip() != line:
            style.append(f"Line {number}: trailing whitespace.")
        if "\t" in line:
            style.append(f"Line {number}: tab indentation; use spaces consistently.")
    if not findings:
        findings.append(Finding(1, "info", "Static checks did not find a known high-confidence bug pattern."))
    return findings, style


def _extract_code(response: str) -> str:
    """Extract code from plain text or common fenced Markdown model responses."""
    stripped = response.strip()
    fenced = re.search(r"```[^\n]*\n(.*?)```", stripped, flags=re.DOTALL)
    if fenced:
        return fenced.group(1).strip("\n") + "\n"
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        return "\n".join(lines[1:]).removesuffix("```").strip("\n") + "\n"
    return stripped + ("\n" if not stripped.endswith("\n") else "")


def _run_python(code: str, tests: str) -> tuple[int, int, str]:
    """Run code and optional generated assertions with a timeout in a temp directory."""
    body = code.rstrip() + "\n\n" + tests
    try:
        test_count = sum(isinstance(node, ast.Assert) for node in ast.walk(ast.parse(tests)))
    except SyntaxError:
        test_count = 1
    test_count = max(1, test_count)
    with tempfile.TemporaryDirectory(prefix="review_squad_") as folder:
        script = os.path.join(folder, "review_run.py")
        with open(script, "w", encoding="utf-8") as handle:
            handle.write(body)
        env = {"PATH": os.environ.get("PATH", ""), "PYTHONIOENCODING": "utf-8", "PYTHONHASHSEED": "0"}
        try:
            completed = subprocess.run(
                [sys.executable, "-I", script], cwd=folder, env=env,
                capture_output=True, text=True, timeout=5, check=False,
            )
            output = (completed.stdout + completed.stderr).strip()
            if completed.returncode == 0:
                return (test_count, test_count, output or "Code and generated checks completed without an error.")
            return (0, test_count, output or f"Process exited with status {completed.returncode}.")
        except subprocess.TimeoutExpired as error:
            output = (error.stdout or b"").decode(errors="replace") if isinstance(error.stdout, bytes) else (error.stdout or "")
            return (0, test_count, output + "\nStopped after the 5-second execution limit.")


def run_review(code: str, *, use_ai: bool) -> ReviewResult:
    findings, style_findings = _static_review(code)
    bug_review = "The bug finder checked the code for syntax errors, unsafe eval(), and a common off-by-one loop pattern."
    style_review = "The style agent checked line length, whitespace, indentation, and basic naming conventions."
    fixed_code = code
    fix_summary = "Offline mode does not rewrite code automatically. Review the findings above and edit the code, or enable Ollama for a suggested rewrite."
    tests = ""
    test_summary = "Offline test writer ran a syntax/runtime smoke check. Enable Ollama to generate assertion-based tests."
    ai_used = False

    if use_ai:
        ai_used = True
        crew = _build_crew(code)
        try:
            crew_result = crew.kickoff()
        except Exception as error:
            message = str(error)
            if "connect" in message.lower() or "ollama" in message.lower():
                host = os.getenv("OLLAMA_HOST", "http://localhost:11434")
                raise RuntimeError(
                    f"Could not use Ollama at {host}. Start Ollama and check that "
                    f"`{os.getenv('OLLAMA_MODEL', 'qwen2.5-coder:7b')}` appears in `ollama list`. Details: {message}"
                ) from error
            raise
        outputs = [task_output.raw for task_output in crew_result.tasks_output]
        if len(outputs) < 4:
            raise RuntimeError("CrewAI returned an incomplete review; one or more agents did not finish their task.")
        bug_review, style_review, fix_response, tests = outputs[:4]
        fix_parts = fix_response.split("SUMMARY:", 1)
        fixed_code = _extract_code(fix_parts[0])
        fix_summary = fix_parts[1].strip() if len(fix_parts) == 2 else "Suggested corrected code generated by the fixer agent."
        tests = _extract_code(tests)
        test_summary = "The test writer generated assertion-based checks for the corrected code."

    passed, total, output = _run_python(fixed_code, tests)
    if passed == 0:
        test_summary += " At least one check failed or the submitted script raised an error."
    else:
        test_summary += " All executed checks passed."
    return ReviewResult(
        findings=findings, style_findings=style_findings,
        bug_review=bug_review, style_review=style_review,
        fixed_code=fixed_code, fix_summary=fix_summary,
        tests=tests, test_summary=test_summary, test_output=output,
        tests_passed=passed, tests_total=total, ai_used=ai_used,
    )
