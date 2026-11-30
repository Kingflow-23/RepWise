# RepWise launch checklist

Fresh synthetic-account runs on local Ollama. Each row links to its Langfuse
trace. Local model API cost is **$0.00/task**;

| Task | Prompt | Model used | Latency | Input / output tokens | API cost | Langfuse trace |
|---|---|---|---:|---|---:|---|
| Schedule workouts (primary) | `Find free time slots for the workouts in my current plan this week.` | `qwen3.5:9b` | 51.72 s | 8,388 / 609 | $0.00 | [trace](https://cloud.langfuse.com/project/cmwv8s6o50ctrad0js5otakqt/traces/828a0cb4a4fd3cdc761e32c8b19449c5) |
| Schedule workouts (fallback) | `Find free time slots for the workouts in my current plan this week.` | `gemma4:12b` | 68.42 s | 7,885 / 491 | $0.00 | [trace](https://cloud.langfuse.com/project/cmwv8s6o50ctrad0js5otakqt/traces/92849d54b0bcb3a15e6864d1382af3ca) |
| Schedule workouts (forced failover) | `Find free time slots for the workouts in my current plan this week.` | `gemma4:12b` | 37.73 s | 7,893 / 504 | $0.00 | [trace](https://cloud.langfuse.com/project/cmwv8s6o50ctrad0js5otakqt/traces/986620ff463b43ce560c987e6e281ef9) |

## Before the demo

- [ ] Use the existing Streamlit or web frontend; no Gradio app is needed.
- [ ] Install both models: `ollama pull qwen3.5:9b` and
  `ollama pull gemma4:12b`.
- [ ] Keep `REPWISE_AGENT_MODEL=qwen3.5:9b` and
  `REPWISE_AGENT_FALLBACK_MODEL=gemma4:12b` (blank disables fallback).
- [ ] Run `python -m pytest tests\agents tests\app\test_agent_api.py tests\app\test_streamlit_agents.py -q`.
- [ ] Demo one read request and one approval-gated action; show measured
  latency/tokens and state that local compute cost is excluded.

Fallback is automatic per failed orchestrator or specialist model call. The
response metrics identify which model answered. See [setup](setup.md) for
configuration and [agent docs](agents.md) for behavior and limits.
