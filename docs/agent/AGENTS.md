# RepWise — coding notes

## Commands and verification

- Python 3.11/3.12. There is no `pyproject.toml`, `pytest.ini`, lint/typecheck/formatter config, Makefile or task runner; don't invent those commands. CI (`.github/workflows/tests.yml`) is the executable baseline: Python 3.12, install CPU PyTorch first (`pip install torch --index-url https://download.pytorch.org/whl/cpu`) because `sentence-transformers` otherwise pulls CUDA, then `pip install -r requirements.txt` and `python -m pytest -q`.
- Layer commands from `docs/architecture.md:153`: `python -m pytest tests\tools -q`, `tests\agents`, `tests\tools\test_mcp_server.py`, `tests\app`, `tests\db`, or `tests\generation tests\retrieval tests\ingestion -q`. Use `python -m pytest -q` for cross-layer changes. `tests/evaluation/` currently has no test files.
- Change → recheck: tool arguments or new tool → sync catalog (below) + `tests\tools` + `docs/tools.md`; agents/approvals/memory/health → `tests\agents` + `python -m scripts.run_agent` (scripted tests can't judge real model choices); MCP → `tests\tools\test_mcp_server.py` + `python -m scripts.mcp_smoke`; API → `tests\app` and keep the owner check on every route; DB → `tests\db` and add columns via `_add_missing_column` so old databases still open.
- Vite frontend (`app/`, Node 20.19+): `npm --prefix app test` (`node --test`) and `npm --prefix app run build` from the root. No backend or Ollama needed for its tests.

## Tests

- `tests/conftest.py` supplies a temp seeded SQLite DB, fixed clock (2030-01-09 10:00 Europe/Paris), fixed health checker and scripted model. The default suite is offline: API tests patch Ollama-backed dependencies, speech tests mock `faster_whisper`, ingestion/retrieval tests use `tmp_path` synthetic data. No corpus is required.
- Live tests are opt-in: `$env:REPWISE_LIVE_TESTS = "1"; python -m pytest tests\integration -q`. The flag is read at import, so set it before pytest. They need Ollama, `REPWISE_CHUNK_FILE`, a prepared corpus and internet access to Photon; CI never sets the flag.
- Focused run example: `python -m pytest tests\tools\test_catalog.py -q` (or add `-k`); single JS file: `npm --prefix app test -- tests\auth.test.js`.

## Generated artifacts and prerequisites

- `config/tools.json` is the authoritative tool catalog, but `input_schema` and `output_models` are generated from Pydantic models in `src/tools/registry.py`. After changing a tool signature or adding a tool, run `python -m scripts.sync_tool_catalog` (`--check` only reports drift). Descriptions, agents, access, approval rules and failure codes are hand-written. Drift fails `tests/tools/test_catalog.py` and prevents the MCP server from starting; `docs/tools.md` must be updated manually.
- The transcript corpus is private and git-ignored. Build chunks with `python -m src.ingestion.chunker`; set `REPWISE_CHUNK_FILE` to one JSONL in `data/corpus/chunks`, but the app loads every JSONL in that folder. Hybrid retrieval needs `python -m src.retrieval.index --build --chunks data/corpus/chunks --index data/corpus/index/semantic.npz`; rebuild after chunks or embedding model change. Use `REPWISE_RETRIEVAL=bm25` to skip embeddings.
- `python -m scripts.run_agent` uses a temp DB, synthetic account and fake calendar but real Ollama, Photon and corpus; output goes to `outputs/agent_runs/` and its PASS check is mechanical, not answer quality. `--multi` and `--approve` variants exist.

## Runtime wiring and config gotchas

- FastAPI: `python -m uvicorn src.api.main:app --reload`. Importing `src.api.main` initializes the SQLite DB and retriever; a missing `REPWISE_CHUNK_FILE` leaves a `MissingRetriever` reporting the setup error rather than silently switching strategy. Streamlit: `python -m streamlit run .\genai_app\streamlit_app.py`; it injects the repo root into `sys.path` and is mostly an HTTP client of `REPWISE_API_URL`. The Vite app proxies `/api` from the same variable and must be restarted when it changes.
- `.env.example` is the canonical template; `config/config.py` calls `load_dotenv()` and resolves relative DB paths against the repo root. Missing `REPWISE_AUTH_SECRET` makes auth routes return HTTP 503. Set both Langfuse keys or neither (one key is an error). `REPWISE_AGENT_MODEL` falls back to `OLLAMA_MODEL`; `REPWISE_HEALTH_CHECK_MODEL` falls back to `OLLAMA_QUERY_EXPANSION_MODEL`.
- MCP (`python -m src.mcp_server.server`) needs `REPWISE_MCP_ACCESS_TOKEN` plus `REPWISE_AUTH_SECRET`, an already-existing DB (start the API once) and a clean tool catalog. Pending actions created there are approved through the API.
- Approval gate in `src/agents/approvals.py`: rules come from `config/tools.json`, arguments are hashed and single-use, actions expire (`REPWISE_APPROVAL_MINUTES`). A model saying "yes" is never approval; only an authenticated `POST .../approve` executes the action. No tool accepts `student_id`—the account comes from trusted `ToolContext`.
- `docs/agents.md` (reported as `docs/AGENTS.md` on Windows) is a domain guide to the six agents, Plan-and-Execute, approvals and memory. `docs/status.md` and `app/README.md` lag the current `app/` code; trust source over those status claims.
- Evaluation is unfinished: `src/evaluation/*.py` are placeholders and `python -m src.evaluation.main` is a no-op.
