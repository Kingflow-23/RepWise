# Implementation status

What works now, what depends on outside services or credentials, and what is
left for the web frontend (`app/`). Last verified on 2026-11-30.

## Implemented and verified

| Area | Status | Verified by |
|---|---|---|
| Six agents (orchestrator + five specialists) | Done | `tests/agents/test_orchestrator.py`, `test_specialists.py`; live `scripts.run_agent` |
| Plan-and-Execute: plan, delegate, check, one replan, bounded steps and time | Done | `tests/agents/test_orchestrator.py` |
| 19 tools, one catalog (`config/tools.json`), consistency check | Done | `tests/tools/test_catalog.py`, MCP startup check |
| Approval gate with pending actions (owner, expiry, hash, single use) | Done | `tests/agents/test_approvals.py`, `tests/app/test_agent_api.py` |
| Draft plans and approval-gated activation | Done | `tests/agents/test_approvals.py`, `tests/tools/test_generate_workout_plan.py` |
| Memory: working, semantic, episodic (90-day retention), no health details | Done | `tests/agents/test_health_and_memory.py` |
| Health check (LLM, English and French, fail closed) replacing the keyword lists | Done | Unit tests with a fake client; live check on `qwen3.5:4b` |
| Shared feedback-adaptation rules for the API and the agent | Done | `tests/app/test_api.py` (existing contract), `tests/tools/test_training_tools.py` |
| MCP server: one entry point, token-bound account, every catalog tool | Done | `tests/tools/test_mcp_server.py`, `python -m scripts.mcp_smoke` |
| Agent, approval and saved-location API routes | Done | `tests/app/test_agent_api.py`, API smoke test with uvicorn |
| Location tools with Photon (geocoding, nearby search, distances), limited to metropolitan France, unrelated places filtered by code | Done | Mocked tests; live checks of French towns, vague names and places abroad |
| Catch-up after missed workouts decided by code, exact moves shown in the approval | Done | `tests/tools/test_training_tools.py`, `tests/agents/test_approvals.py`, live multi-agent run |
| Key facts (available days vs workout days) and places list written by code | Done | `tests/agents/test_orchestrator.py`, live runs |
| Calendar tools (Google adapter, internal booking record, slots with time zones) | Done | Mocked tests, including daylight saving |
| Midweek calendar scheduling: skip past workout dates, keep remaining current-week workouts, use next week after all planned days pass | Done | `tests/tools/test_calendar_tools.py` |
| Existing RAG, generation and evaluation behaviour | Preserved | Full suite |
| Streamlit app (`genai_app/`): profile, plans, feedback, assistant, approvals, progress metrics, saved location, Calendar, system settings, refreshed native theme and account deletion | Done | `tests/app/test_streamlit_app.py`, `tests/app/test_streamlit_agents.py`, `tests/app/test_auth.py` |
| Vite/Three.js web app (`app/`): sign-in, profile setup, plan generation, drafts, feedback, assistant, approvals, location maps, routing, calendar, memory and workout history | Partial | `app/tests/`; `npm --prefix app test`, `npm --prefix app run build` |

## Depends on external services or credentials

| Feature | Needs | Without it |
|---|---|---|
| Agents, plan generation, health check | Ollama with `REPWISE_AGENT_MODEL` and `REPWISE_HEALTH_CHECK_MODEL` | The agent says the model is unreachable and changes nothing. The health check fails closed, so nothing is adapted automatically. |
| Plan generation, `search_documents` | The prepared corpus (`REPWISE_CHUNK_FILE`) and, for hybrid retrieval, the semantic index | `retrieval_error` / `search_unavailable` |
| Real calendar slots and bookings | One local Google OAuth Desktop client; each Streamlit user connects from **Location & calendar** | `calendar_not_connected`. Moving workouts within the plan still works. Public hosting needs a web OAuth flow. |
| Nearby places | Internet access to Photon (`REPWISE_PHOTON_URL`). The public server rate-limits bursts of requests. | `places_unavailable` |
| MCP server | A login token (`REPWISE_MCP_ACCESS_TOKEN`) and the API's secret | The server refuses to start. |

Account deletion removes the user's RepWise records and local Google Calendar
credentials. Events previously created in Google Calendar remain there and must
be deleted separately in Google Calendar if desired.

## Web frontend still in progress

The Vite/Three.js frontend in `app/` is an additional client, not the complete
local setup. It now provides sign-in and account deletion, profile setup, plan
generation and history, active-program viewing, draft previews, workout feedback
and logging, the agent chat, approval and decline controls, saved decisions,
location sharing and saved locations, nearby-place maps and routes, Google
Calendar status, memory, and speech dictation.

The remaining gaps are primarily feature parity and product-hardening rather
than missing agent/API contracts:

- Streamlit remains the reference local UI for system diagnostics and the
  account-management workflow.
- Draft activation remains approval-gated and is not exposed as a web-only
  activation shortcut.
- The web client depends on local browser APIs and a running FastAPI proxy.

See [the approval contract](agents.md#contract-for-the-frontend) and the
[web frontend guide](../app/README.md).

## Known limitations

- **Model quality.** Routing, task wording and answer prose come from a local 9B
  model. Code guards facts, dates, approvals and safety, but wording can still be
  imperfect. Rerun `python -m scripts.run_agent` after changing prompts or models.
- **Conversation history lasts only while the process runs.** It is per
  `conversation_id`. Long-term context comes from semantic and episodic memory.
- **Agent requests are synchronous.** A request that generates a plan can take one
  to two minutes on a local model.
- **The health check flags; it doesn't diagnose.** An unclear comment can be
  flagged, and then the student approves the action or adapts manually.
- **Map data** (OpenStreetMap) can be incomplete or out of date, and never shows
  stock or opening hours. Unrelated shops are filtered by name, so a shop with a
  neutral name ("Sport System") can still be a running or team-sport shop.
- **Only metropolitan France is served.** Overseas departments and other
  countries are refused; widen `service_area` in `config/places.json` to change
  that.
- **Security** suits a local course project; see
  [security limits](api.md#security-limits). The MCP server is for a trusted,
  local stdio host only.
