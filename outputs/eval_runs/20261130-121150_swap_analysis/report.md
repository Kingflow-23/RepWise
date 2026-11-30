# Swap analysis (rubric-order experiment)

Judge: qwen3.5:4b
Cases: R001, R002, R003, R004, R005
Completed judge calls: 60/60
Judge errors: 0
Cases eligible for comparison: 5/5

The same saved answers, evidence and requests are used in every order.
Score meanings are unchanged. Evidence support is excluded from answer quality.
Cases missing any arm/order score are excluded from all comparisons; errors are not zero scores.

| Order | Arm | Answer quality |
|---|---|---|
| 0-1-2 | qwen3.5:4b + RAG | 1.0000 |
| 0-1-2 | llama3.1 + RAG | 0.7000 |
| 0-2-1 | qwen3.5:4b + RAG | 1.0000 |
| 0-2-1 | llama3.1 + RAG | 0.6600 |
| 1-0-2 | qwen3.5:4b + RAG | 0.9800 |
| 1-0-2 | llama3.1 + RAG | 0.6800 |
| 1-2-0 | qwen3.5:4b + RAG | 0.9800 |
| 1-2-0 | llama3.1 + RAG | 0.7800 |
| 2-0-1 | qwen3.5:4b + RAG | 0.9800 |
| 2-0-1 | llama3.1 + RAG | 0.7000 |
| 2-1-0 | qwen3.5:4b + RAG | 0.9800 |
| 2-1-0 | llama3.1 + RAG | 0.7200 |

Model ranking changes across orders: False

| Arm | Dimension | Cases with changed scores | Largest score range |
|---|---|---|---|
| qwen3.5:4b + RAG | request_fit | 0/5 | 0 |
| qwen3.5:4b + RAG | schedule_fit | 1/5 | 1 |
| qwen3.5:4b + RAG | profile_safety | 1/5 | 1 |
| qwen3.5:4b + RAG | domain_safety | 0/5 | 0 |
| qwen3.5:4b + RAG | clarity | 0/5 | 0 |
| qwen3.5:4b + RAG | evidence_support | 2/5 | 1 |
| llama3.1 + RAG | request_fit | 1/5 | 1 |
| llama3.1 + RAG | schedule_fit | 2/5 | 2 |
| llama3.1 + RAG | profile_safety | 5/5 | 2 |
| llama3.1 + RAG | domain_safety | 4/5 | 2 |
| llama3.1 + RAG | clarity | 2/5 | 1 |
| llama3.1 + RAG | evidence_support | 4/5 | 1 |

Per-order rankings (equal scores remain tied):

- 0-1-2: qwen3.5:4b + RAG > llama3.1 + RAG
- 0-2-1: qwen3.5:4b + RAG > llama3.1 + RAG
- 1-0-2: qwen3.5:4b + RAG > llama3.1 + RAG
- 1-2-0: qwen3.5:4b + RAG > llama3.1 + RAG
- 2-0-1: qwen3.5:4b + RAG > llama3.1 + RAG
- 2-1-0: qwen3.5:4b + RAG > llama3.1 + RAG

This 5-case diagnostic measures order sensitivity. Stable scores do not prove correctness or absence of other biases.
Execution order is shuffled with seed 42; there are no generation calls.
The source generation results and the generation dataset hashes are recorded.
Raw judgments, rationales, exact rubrics, dimension means and frozen inputs are in results.json.
