# Code Review & Debug Squad

A Streamlit code assistant that uses four collaborating agents, powered by your local Ollama model `qwen2.5-coder:7b`. Nothing is sent to a hosted LLM provider.

## 1. Prepare Ollama

Open PowerShell and make sure the model is available:

```powershell
ollama pull qwen2.5-coder:7b
ollama list
```

Keep the Ollama app running. If its local service is not already running, start it in a separate terminal:

```powershell
ollama serve
```

Ollama's default local endpoint is `http://localhost:11434`.

## 2. Install and launch the app

From the project folder, run:

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run streamlit_app.py
```

The **Use Ollama agents** option is on by default. To use a different local Ollama model or endpoint, set these optional variables before launching:

```powershell
$env:OLLAMA_MODEL = "qwen2.5-coder:7b"
$env:OLLAMA_HOST = "http://localhost:11434"
streamlit run streamlit_app.py
```

The app's offline option uses lightweight static checks and a runtime smoke check; it does not generate a model-based fix or assertion tests.

## Agent workflow

CrewAI orchestrates the agents with a sequential process. Each agent uses the local Ollama model, and later tasks receive previous findings as context:

1. **Bug finder** reviews logic, edge cases, and runtime risks. Basic AST checks add concrete findings.
2. **Style/lint agent** checks naming, readability, and Python conventions. Basic style checks supplement its review.
3. **Fixer** returns corrected Python and a short summary based on the reviews.
4. **Test writer** generates assertion-based checks for the corrected code; the runner executes them and displays the output.

The review page provides separate agent tabs, a consolidated test result, and a download button for the corrected code. The crew and task definitions live in `review_engine.py` so the agent roles and handoffs are visible for the project demo.

## Execution safety

The demo runner uses a temporary directory, isolated Python mode, a minimal environment, captured output, and a five-second timeout. This is **not a secure sandbox**: arbitrary Python can still access host resources. Only run code you trust. For public submissions, execute code in a hardened container or dedicated sandbox service with network disabled and CPU, memory, filesystem, and process limits.

## Project files

- `streamlit_app.py` — Streamlit interface
- `review_engine.py` — CrewAI agents and tasks, Ollama configuration, static checks, and demo runner
- `.streamlit/config.toml` — light/dark app theme
- `requirements.txt` — Streamlit and CrewAI with Ollama/LiteLLM support
