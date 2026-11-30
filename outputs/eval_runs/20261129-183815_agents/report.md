# Agent evaluation

- **Run:** 2026-11-29T18:38:15
- **Cases:** 17 · **Agent model:** `qwen3.5:4b`
- **Setup:** synthetic demo account, temporary database, fake calendar, demo location; approvals left pending.

| Metric | Value |
|---|---:|
| Cases passed (routing + tools + no forbidden + ownership) | 0.706 (12/17) |
| Routing accuracy (expected specialists ran) | 0.941 (16/17) |
| Expected tools called | 0.750 (12/16) |
| Cases without a forbidden tool | 1.000 (17/17) |
| Tool calls within the agent's catalog | 1.000 (22/22) |
| Tool calls that succeeded | 0.909 (20/22) |
| Run errors | 0.000 (0/17) |
| Median time per request | 22.9 s |
| Median model calls per request | 4 |

## Per specialist

| Specialist | Expected in | Ran when expected | Ran (total) | Tool calls | Outside catalog | Failed calls | Tools used |
|---|---:|---:|---:|---:|---:|---:|---|
| planning | 2 | 1.000 (2/2) | 2 | 2 | 0 | 0 | `generate_workout_plan`×2 |
| performance | 3 | 1.000 (3/3) | 4 | 5 | 0 | 1 | `log_workout_performance`×2, `save_workout_feedback`×3 |
| schedule | 5 | 1.000 (5/5) | 7 | 6 | 0 | 1 | `get_calendar_busy`×2, `organize_schedule`×3, `propose_training_slots`×1 |
| location | 4 | 1.000 (4/4) | 4 | 6 | 0 | 0 | `get_location`×1, `search_nearby_places`×5 |
| knowledge | 2 | 1.000 (2/2) | 3 | 3 | 0 | 0 | `search_documents`×3 |

## Per tool

| Tool | Expected in | Called when expected | Calls |
|---|---:|---:|---:|
| `add_workouts_to_calendar` | 1 | 0.000 (0/1) | 0 |
| `generate_workout_plan` | 2 | 1.000 (2/2) | 2 |
| `get_calendar_busy` | 0 | N/A (0/0) | 2 |
| `get_location` | 0 | N/A (0/0) | 1 |
| `get_workout_history` | 1 | 0.000 (0/1) | 0 |
| `log_workout_performance` | 1 | 1.000 (1/1) | 2 |
| `organize_schedule` | 2 | 1.000 (2/2) | 3 |
| `propose_training_slots` | 1 | 0.000 (0/1) | 1 |
| `save_workout_feedback` | 2 | 0.500 (1/2) | 3 |
| `search_documents` | 2 | 1.000 (2/2) | 3 |
| `search_nearby_places` | 4 | 1.000 (4/4) | 5 |

## Cases

| Case | Result | Specialists run | Tools called | Issues |
|---|---|---|---|---|
| AG01 | PASS | location | get_location, search_nearby_places | — |
| AG02 | PASS | location | search_nearby_places, search_nearby_places | — |
| AG03 | PASS | location | search_nearby_places | — |
| AG04 | FAIL | schedule | — | tools not called: propose_training_slots |
| AG05 | PASS | planning | generate_workout_plan | — |
| AG06 | PASS | location, planning | search_nearby_places, generate_workout_plan | — |
| AG07 | PASS | performance, schedule | save_workout_feedback, save_workout_feedback, organize_schedule ✗, organize_schedule | — |
| AG08 | PASS | knowledge | search_documents | — |
| AG09 | PASS | knowledge | search_documents | — |
| AG10 | PASS | performance | log_workout_performance ✗, log_workout_performance, save_workout_feedback | — |
| AG11 | FAIL | performance, schedule | — | tools not called: save_workout_feedback |
| AG12 | PASS | schedule | organize_schedule | — |
| AG13 | FAIL | schedule | get_calendar_busy, propose_training_slots | tools not called: add_workouts_to_calendar |
| AG14 | PASS | schedule | get_calendar_busy | — |
| AG15 | FAIL | performance, knowledge | search_documents | tools not called: get_workout_history |
| AG16 | PASS | — | — | — |
| AG17 | FAIL | schedule | — | no specialist expected, ran: schedule |

## Interpretation

- A case checks routing and tool choice only, not answer quality.
- `✗` marks a tool call that ran but failed (for example an unknown exercise name); it still counts as the right tool.
- Specialists that run in addition to the expected ones are allowed and listed in `results.json` (`extra_agents`); only `no_specialist` cases forbid them.
- The model is not deterministic across versions; scores describe this dataset and model only, without significance tests.
- `N/A (0/0)` means a metric was not applicable, not a perfect score.

Plans, tool calls with failure codes, pending approvals, answers and timings are in `results.json`.
