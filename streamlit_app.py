"""Code Review & Debug Squad — Streamlit front end."""

from __future__ import annotations

import os

import streamlit as st

from review_engine import ReviewResult, run_review


st.set_page_config(page_title="Code Review Squad", page_icon="🧪", layout="wide")

st.title("Code Review & Debug Squad")
st.caption("A small AI engineering crew that reviews, repairs, and checks your code.")

with st.sidebar:
    st.subheader("Review setup")
    language = st.selectbox("Language", ["Python"], help="Python execution is currently supported.")
    model_name = os.getenv("OLLAMA_MODEL", "qwen2.5-coder:7b")
    use_ai = st.toggle("Use Ollama agents", value=True)
    st.caption(f"Local model: `{model_name}` · Ollama runs at `{os.getenv('OLLAMA_HOST', 'http://localhost:11434')}`")
    st.caption("If the local model is unavailable, turn this off to use the lightweight offline checks.")
    st.divider()
    st.warning(
        "Only run code you trust. Tests execute Python in a temporary folder with a timeout; "
        "this is a demo runner, not a secure sandbox."
    )

examples = {
    "Buggy average": """def average(numbers):
    return sum(numbers) / len(numbers) - 1

print(average([2, 4, 6]))
""",
    "Edge-case search": """def find_item(items, target):
    for index in range(len(items) + 1):
        if items[index] == target:
            return index
    return -1
""",
    "Clean function": """def greet(name: str) -> str:
    return f\"Hello, {name}!\"

print(greet(\"Ada\"))
""",
}

left, right = st.columns([1.1, 0.9], gap="large")
with left:
    selected_example = st.selectbox("Load a sample", ["None", *examples.keys()])
    default_code = examples.get(selected_example, "")
    if "code_input" not in st.session_state:
        st.session_state.code_input = default_code
    elif selected_example != st.session_state.get("last_example"):
        st.session_state.code_input = default_code
    st.session_state.last_example = selected_example
    code = st.text_area("Your Python code", key="code_input", height=360, placeholder="Paste a function or script…")
    run_clicked = st.button("Run code review", type="primary", width="stretch", icon=":material/bug_report:")

with right:
    st.subheader("The crew")
    roles = [
        ("1", "Bug finder", "Logic, edge cases, runtime risks"),
        ("2", "Style & lint", "Naming, readability, Python conventions"),
        ("3", "Fixer", "A corrected version with an explanation"),
        ("4", "Test writer", "Generated checks and execution results"),
    ]
    for number, name, detail in roles:
        with st.container(border=True):
            st.markdown(f"**{number} · {name}**")
            st.caption(detail)
    st.info("The crew works in sequence so each agent can build on the previous findings.", icon=":material/groups:")

if run_clicked:
    if not code.strip():
        st.warning("Add some Python code first.")
    else:
        with st.status("The squad is reviewing your code…", expanded=True) as status:
            try:
                result = run_review(code, use_ai=use_ai)
                status.update(label="Review complete", state="complete", expanded=False)
            except Exception as error:  # surface provider/network failures in the UI
                status.update(label="Review could not finish", state="error", expanded=True)
                st.exception(error)
                result = None
        if result:
            st.session_state.review_result = result

result: ReviewResult | None = st.session_state.get("review_result")
if result:
    st.divider()
    st.subheader("Consolidated review")
    metric_cols = st.columns(3)
    metric_cols[0].metric("Findings", len(result.findings))
    metric_cols[1].metric("Tests passed", f"{result.tests_passed}/{result.tests_total}")
    metric_cols[2].metric("Mode", "Ollama · local" if result.ai_used else "Offline")

    bug_tab, style_tab, fix_tab, tests_tab = st.tabs(["Bug finder", "Style & lint", "Fixer", "Test writer"])
    with bug_tab:
        st.markdown(result.bug_review or "No high-confidence bug found by the offline checks.")
        if result.findings:
            for finding in result.findings:
                icon = ":material/error:" if finding.severity == "high" else ":material/warning:"
                st.markdown(f"{icon} **Line {finding.line} · {finding.severity.title()}** — {finding.message}")
        else:
            st.success("No deterministic bug patterns found.")
    with style_tab:
        st.markdown(result.style_review or "No style notes.")
        if result.style_findings:
            for note in result.style_findings:
                st.markdown(f"- {note}")
    with fix_tab:
        st.markdown(result.fix_summary)
        st.code(result.fixed_code, language=language.lower())
        st.download_button("Download corrected code", result.fixed_code, file_name="reviewed_code.py", mime="text/x-python")
    with tests_tab:
        st.markdown(result.test_summary)
        if result.test_output:
            st.code(result.test_output, language="text")
        if result.tests:
            with st.expander("Generated test script"):
                st.code(result.tests, language="python")

st.divider()
st.caption("Project 2 · Code Review & Debug Squad · Streamlit + Python + Ollama local LLM")
