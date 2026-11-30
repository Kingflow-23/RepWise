# Agent evaluation

- **Run:** 2026-11-29T14:55:12 · smoke
- **Cases:** 2 · **Agent model:** `qwen3.5:4b`
- **Setup:** synthetic demo account, temporary database, fake calendar, demo location; approvals left pending.

| Metric | Value |
|---|---:|
| Cases passed (routing + tools + no forbidden + ownership) | 1.000 (2/2) |
| Routing accuracy (expected specialists ran) | 1.000 (2/2) |
| Expected tools called | 1.000 (2/2) |
| Cases without a forbidden tool | 1.000 (2/2) |
| Tool calls within the agent's catalog | 1.000 (4/4) |
| Tool calls that succeeded | 1.000 (4/4) |
| Run errors | 0.000 (0/2) |
| Median time per request | 93.9 s |
| Median model calls per request | 4.5 |

## Per specialist

| Specialist | Expected in | Ran when expected | Ran (total) | Tool calls | Outside catalog | Failed calls | Tools used |
|---|---:|---:|---:|---:|---:|---:|---|
| planning | 0 | N/A (0/0) | 0 | 0 | 0 | 0 | — |
| performance | 0 | N/A (0/0) | 0 | 0 | 0 | 0 | — |
| schedule | 0 | N/A (0/0) | 0 | 0 | 0 | 0 | — |
| location | 2 | 1.000 (2/2) | 2 | 4 | 0 | 0 | `get_location`×1, `search_nearby_places`×3 |
| knowledge | 0 | N/A (0/0) | 0 | 0 | 0 | 0 | — |

## Per tool

| Tool | Expected in | Called when expected | Calls |
|---|---:|---:|---:|
| `get_location` | 0 | N/A (0/0) | 1 |
| `search_nearby_places` | 2 | 1.000 (2/2) | 3 |

## Cases

| Case | Result | Specialists run | Tools called | Issues |
|---|---|---|---|---|
| AG01 | PASS | location | get_location, search_nearby_places | — |
| AG02 | PASS | location | search_nearby_places, search_nearby_places | — |

## Interpretation

- A case checks routing and tool choice only, not answer quality.
- `✗` marks a tool call that ran but failed (for example an unknown exercise name); it still counts as the right tool.
- Specialists that run in addition to the expected ones are allowed and listed in `results.json` (`extra_agents`); only `no_specialist` cases forbid them.
- The model is not deterministic across versions; scores describe this dataset and model only, without significance tests.
- `N/A (0/0)` means a metric was not applicable, not a perfect score.

Plans, tool calls with failure codes, pending approvals, answers and timings are in `results.json`.
