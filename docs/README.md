# RepWise documentation

Each topic has one home. Start with the question you have:

For current capabilities and known limitations, see
[implementation status](status.md).

| I want to... | Read |
|---|---|
| Check agent launch readiness, measured smoke tests, limits and known gaps | [Agent launch checklist](launch-checklist.md) |
| Use the Streamlit app, create a weekly plan, log workouts, or book a calendar event | [Streamlit user guide](user-guide.md) |
| Try the experimental Vite/Three.js web frontend | [Web frontend guide](../app/README.md) |
| Install and run RepWise, or look up a setting | [Setup and configuration](setup.md) |
| Understand how the system fits together, or change the code | [Architecture](architecture.md) |
| Understand the six agents, Plan-and-Execute, memory and approvals | [The agents](agents.md) |
| Look up a tool: owner, parameters, approval, errors | [Agent tools](tools.md) |
| Connect RepWise to an MCP host | [The MCP server](mcp.md) |
| Use the routes, or check how accounts and data are stored | [API and database](api.md) |
| See how a request becomes a validated plan | [The RAG pipeline](rag_pipeline.md) |
| Know what the transcripts can and can't support | [Knowledge base](knowledge_base.md) |
| See how we measure quality, and what we found | [Evaluation](evaluation.md) |
| Learn how AI tools were used in this project | [AI-use declaration](ai-use.md) |
| Know what is finished, what needs credentials, and what is left | [Implementation status](status.md) |

The original design inputs are in [`agent/`](agent): the
[completed agent sheet](agent/RepWise_Completed_Agent_Sheet.xlsx) and the
[planning and memory note](agent/Planning_and_Memory.md).

Preparing transcripts is covered by the [corpus guide](../data/corpus/README.md),
next to the data it describes.
