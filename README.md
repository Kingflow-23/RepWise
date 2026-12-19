# RepWise

**A local multi-agent fitness assistant whose plans you can inspect.**

RepWise searches prepared fitness transcripts, asks a local Ollama model to
draft a workout plan, checks the plan against your schedule and equipment, and
shows the sources behind it. One orchestrator and five specialist agents also
let you ask for more:

- "Find a gym near me and create a training programme."
- "I missed two workouts; organise the rest of my week."
- "How much rest between sets do the documents recommend?"

Assistant-proposed changes to your plan and calendar bookings wait for your
explicit approval. The **Create a plan** page is a direct user action: its new
plan becomes active immediately and archives the previous active plan. When the
Assistant proposes a replacement plan, it is saved as a draft and waits for
approval.

It is a learning prototype for general fitness planning, not a medical or
coaching service. It does not diagnose injuries or guarantee that a plan is safe.
When you mention pain or injury, RepWise does not change your training
automatically and suggests seeing a health professional.

## How it fits together

```mermaid
flowchart LR
    Student --> UI[Web app / Streamlit]
    UI -->|HTTP + token| API[FastAPI]
    Host[MCP host] -->|stdio| MCP[MCP server]
    API --> Orchestrator
    subgraph Agents
        Orchestrator --> Planning
        Orchestrator --> Performance[Performance & Adaptation]
        Orchestrator --> Schedule[Schedule & Calendar]
        Orchestrator --> Location
        Orchestrator --> Knowledge[Fitness Knowledge]
    end
    Agents --> Gate[Approval gate]
    MCP --> Gate
    Gate --> Tools[19 tools<br/>config/tools.json]
    Tools --> DB[(SQLite)]
    Tools --> RAG[RAG plan pipeline]
    Tools --> Ext[Google Calendar,<br/>OpenStreetMap]
    RAG --> Ollama[Local Ollama models]
```

| Agent | Does |
|---|---|
| Orchestrator | Reads your profile and plan, decides which specialists to use, coordinates them, and writes one answer. |
| Workout Planning | Generates validated, evidence-based weekly programmes. |
| Performance & Adaptation | Records completed or missed workouts and adjusts the next one within guardrails. |
| Schedule & Calendar | Finds free time in your calendar, moves workouts, and books approved sessions. |
| Location | Finds nearby gyms, fitness equipment shops and supplement shops. |
| Fitness Knowledge | Answers from the curated transcripts, with sources. |

## Quick start

You need Python 3.11 or 3.12, [Ollama](https://ollama.com/) and an authorized
prepared transcript corpus. Corpus files and model weights stay local and aren't
in this repository. The [setup guide](docs/setup.md) has every step.

```powershell
python -m venv .venv; .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env        # then set REPWISE_AUTH_SECRET and REPWISE_CHUNK_FILE
ollama pull qwen3.5:9b; ollama pull qwen3.5:4b

python -m uvicorn src.api.main:app --reload          # backend API
python -m streamlit run .\genai_app\streamlit_app.py  # Streamlit UI
python -m scripts.run_agent                           # the agents, on a demo account
python -m pytest -q                                   # tests (no Ollama needed)
```

For the Streamlit workflow—including workout logging, calendar booking, and
account deletion—see the [user guide](docs/user-guide.md).
An additional [Vite/Three.js web frontend](app/README.md) supports sign-in,
profiles, plan generation, workout feedback, the assistant and approval queue,
location and route maps, calendar setup, memory, and saved-plan history.

The MCP server (`python -m src.mcp_server.server`) is optional. It serves the same tools to an
MCP host; see [the MCP guide](docs/mcp.md).

## Documentation

The [documentation hub](docs/README.md) has one guide per topic:

- [architecture](docs/architecture.md)
- [the agents](docs/agents.md), with Plan-and-Execute, memory and approvals
- [the tools](docs/tools.md)
- [the API](docs/api.md)
- [using the Streamlit app](docs/user-guide.md)
- [the RAG pipeline](docs/rag_pipeline.md)
- [evaluation](docs/evaluation.md)
- [implementation status](docs/status.md)

## Important limits

RepWise checks plan structure, schedule constraints, equipment declarations, and
that cited source IDs were retrieved. These checks cannot prove that a source
supports an exercise, that advice is medically appropriate, or that a model
followed every instruction.

Agent answers come from a local model. Code checks tool results, approvals and
dates, but the model's wording can still be imperfect. Authentication is suitable
for a local course project and hasn't had a security review; see
[security limits](docs/api.md#security-limits).

## Examples 

### Proposition of a program

<img width="1600" height="854" alt="Propose a prog" src="https://github.com/user-attachments/assets/d2122b27-ec62-4fb4-9973-ddc3ee3786e0" />

### Free time search

<img width="1600" height="848" alt="Calendar free time checking" src="https://github.com/user-attachments/assets/0cef056c-57b9-430a-a5f3-dc2d1f439c47" />

### Location Agent 

<img width="1600" height="755" alt="Find Gym" src="https://github.com/user-attachments/assets/c88a94f1-abc9-48b4-9954-6bb07db97e4b" />
<img width="1600" height="841" alt="Find haltère" src="https://github.com/user-attachments/assets/fdd2a0c9-f360-4c21-ad73-09f235d43778" />
<img width="1600" height="857" alt="Find shop" src="https://github.com/user-attachments/assets/dd430630-233a-49cf-b543-adf1d4e2d509" />

### Remember fact 

<img width="1600" height="848" alt="Remember Fact" src="https://github.com/user-attachments/assets/07d486f4-1e11-415f-b64e-94507e5d3353" />

A frontend more oriented user usage was implemented, see the front done in app/
