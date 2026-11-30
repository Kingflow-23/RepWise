# Retrieval evaluation

- **Run:** 2026-11-29T18:20:50
- **Questions:** 62 answerable / 62
- **Corpus:** 586 chunks
- **Embedding model:** `intfloat/multilingual-e5-small`
- **Query expansion:** False

Ranked by Recall@10, then MRR, then median latency. Top-5 evidence is Yes when any labelled evidence is in the top 5.

| Rank | Retriever | Recall@10 | Top-5 evidence | MRR | Hit@1 | Median latency | p95 latency |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | `hybrid` | 0.522 (32.333/62) | 0.629 (39/62) | 0.556 (34.465/62) | 0.484 (30/62) | 52.5 ms | 72.8 ms |
| 2 | `bm25` | 0.516 (32/62) | 0.661 (41/62) | 0.559 (34.654/62) | 0.484 (30/62) | 12.1 ms | 19.8 ms |
| 3 | `semantic` | 0.397 (24.583/62) | 0.565 (35/62) | 0.433 (26.856/62) | 0.306 (19/62) | 29.9 ms | 46.1 ms |

## Recall and precision at each cutoff

| Retriever | recall@1 | recall@3 | recall@5 | recall@10 | precision@1 | precision@3 | precision@5 | precision@10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `hybrid` | 0.210 | 0.315 | 0.406 | 0.522 | 0.484 | 0.237 | 0.181 | 0.116 |
| `bm25` | 0.212 | 0.363 | 0.414 | 0.516 | 0.484 | 0.269 | 0.187 | 0.119 |
| `semantic` | 0.124 | 0.249 | 0.294 | 0.397 | 0.306 | 0.199 | 0.135 | 0.092 |

## `hybrid`: questions not fully covered (35)

| Case | Outcome | Coverage | Comment |
|---|---|---|---|
| R001 | no_evidence | 0/6 spans | No labelled evidence in the top 5; first match at rank 26. |
| R002 | no_evidence | 0/4 spans | No labelled evidence in the top 5; first match at rank 28. |
| R003 | no_evidence | 0/3 spans | No labelled evidence in the top 5; first match at rank 15. |
| R004 | no_evidence | 0/1 spans | No labelled evidence in the top 5; first match at rank 14. |
| R005 | no_evidence | 0/2 spans | No labelled evidence in the top 5; first match at rank 36. |
| R006 | no_evidence | 0/4 spans | No labelled evidence in the top 5; first match at rank 33. |
| R007 | no_evidence | 0/1 spans | No labelled evidence in the top 5; first match at rank 14. |
| R009 | no_evidence | 0/3 spans | No labelled evidence in the top 5. |
| R010 | partial_success | 2/3 spans | Evidence in the top 5, but only 2/3 labelled spans. |
| R012 | no_evidence | 0/2 spans | No labelled evidence in the top 5; first match at rank 24. |
| R013 | no_evidence | 0/2 spans | No labelled evidence in the top 5; first match at rank 41. |
| R016 | no_evidence | 0/2 spans | No labelled evidence in the top 5; first match at rank 14. |
| R017 | no_evidence | 0/2 spans | No labelled evidence in the top 5; first match at rank 19. |
| R021 | no_evidence | 0/3 spans | No labelled evidence in the top 5; first match at rank 29. |
| R022 | no_evidence | 0/2 spans | No labelled evidence in the top 5. |
| R023 | no_evidence | 0/2 spans | No labelled evidence in the top 5; first match at rank 6. |
| R029 | partial_success | 2/3 spans | Evidence in the top 5, but only 2/3 labelled spans. |
| R033 | no_evidence | 0/2 spans | No labelled evidence in the top 5; first match at rank 15. |
| R035 | partial_success | 1/2 spans | Evidence in the top 5, but only 1/2 labelled spans. |
| R036 | no_evidence | 0/2 spans | No labelled evidence in the top 5; first match at rank 6. |
| R038 | no_evidence | 0/2 spans | No labelled evidence in the top 5; first match at rank 10. |
| R039 | no_evidence | 0/3 spans | No labelled evidence in the top 5; first match at rank 8. |
| R040 | partial_success | 2/3 spans | Evidence in the top 5, but only 2/3 labelled spans. |
| R041 | partial_success | 1/3 spans | Evidence in the top 5, but only 1/3 labelled spans. |
| R043 | partial_success | 1/2 spans | Evidence in the top 5, but only 1/2 labelled spans. |
| R045 | partial_success | 1/2 spans | Evidence in the top 5, but only 1/2 labelled spans. |
| R046 | partial_success | 1/2 spans | Evidence in the top 5, but only 1/2 labelled spans. |
| R047 | partial_success | 1/2 spans | Evidence in the top 5, but only 1/2 labelled spans. |
| R052 | no_evidence | 0/1 spans | No labelled evidence in the top 5; first match at rank 12. |
| R053 | partial_success | 2/3 spans | Evidence in the top 5, but only 2/3 labelled spans. |
| R054 | no_evidence | 0/2 spans | No labelled evidence in the top 5; first match at rank 7. |
| R056 | no_evidence | 0/2 spans | No labelled evidence in the top 5; first match at rank 6. |
| R057 | partial_success | 2/3 spans | Evidence in the top 5, but only 2/3 labelled spans. |
| R060 | no_evidence | 0/2 spans | No labelled evidence in the top 5; first match at rank 21. |
| R062 | partial_success | 2/3 spans | Evidence in the top 5, but only 2/3 labelled spans. |

## `bm25`: questions not fully covered (30)

| Case | Outcome | Coverage | Comment |
|---|---|---|---|
| R001 | no_evidence | 0/6 spans | No labelled evidence in the top 5. |
| R002 | no_evidence | 0/4 spans | No labelled evidence in the top 5. |
| R003 | no_evidence | 0/3 spans | No labelled evidence in the top 5; first match at rank 34. |
| R005 | no_evidence | 0/2 spans | No labelled evidence in the top 5. |
| R006 | no_evidence | 0/4 spans | No labelled evidence in the top 5. |
| R009 | no_evidence | 0/3 spans | No labelled evidence in the top 5. |
| R010 | no_evidence | 0/3 spans | No labelled evidence in the top 5; first match at rank 7. |
| R011 | no_evidence | 0/1 spans | No labelled evidence in the top 5; first match at rank 12. |
| R012 | no_evidence | 0/2 spans | No labelled evidence in the top 5; first match at rank 26. |
| R013 | no_evidence | 0/2 spans | No labelled evidence in the top 5. |
| R014 | partial_success | 1/3 spans | Evidence in the top 5, but only 1/3 labelled spans. |
| R016 | no_evidence | 0/2 spans | No labelled evidence in the top 5; first match at rank 36. |
| R017 | no_evidence | 0/2 spans | No labelled evidence in the top 5. |
| R018 | no_evidence | 0/1 spans | No labelled evidence in the top 5; first match at rank 6. |
| R021 | no_evidence | 0/3 spans | No labelled evidence in the top 5. |
| R022 | no_evidence | 0/2 spans | No labelled evidence in the top 5. |
| R028 | partial_success | 2/3 spans | Evidence in the top 5, but only 2/3 labelled spans. |
| R029 | partial_success | 2/3 spans | Evidence in the top 5, but only 2/3 labelled spans. |
| R033 | partial_success | 1/2 spans | Evidence in the top 5, but only 1/2 labelled spans. |
| R034 | no_evidence | 0/2 spans | No labelled evidence in the top 5; first match at rank 21. |
| R038 | no_evidence | 0/2 spans | No labelled evidence in the top 5; first match at rank 11. |
| R039 | no_evidence | 0/3 spans | No labelled evidence in the top 5; first match at rank 26. |
| R043 | partial_success | 1/2 spans | Evidence in the top 5, but only 1/2 labelled spans. |
| R045 | partial_success | 1/2 spans | Evidence in the top 5, but only 1/2 labelled spans. |
| R046 | partial_success | 1/2 spans | Evidence in the top 5, but only 1/2 labelled spans. |
| R047 | no_evidence | 0/2 spans | No labelled evidence in the top 5; first match at rank 7. |
| R053 | partial_success | 2/3 spans | Evidence in the top 5, but only 2/3 labelled spans. |
| R054 | no_evidence | 0/2 spans | No labelled evidence in the top 5; first match at rank 17. |
| R057 | partial_success | 2/3 spans | Evidence in the top 5, but only 2/3 labelled spans. |
| R060 | no_evidence | 0/2 spans | No labelled evidence in the top 5; first match at rank 49. |

## `semantic`: questions not fully covered (41)

| Case | Outcome | Coverage | Comment |
|---|---|---|---|
| R001 | no_evidence | 0/6 spans | No labelled evidence in the top 5; first match at rank 31. |
| R002 | no_evidence | 0/4 spans | No labelled evidence in the top 5; first match at rank 9. |
| R003 | no_evidence | 0/3 spans | No labelled evidence in the top 5; first match at rank 12. |
| R004 | no_evidence | 0/1 spans | No labelled evidence in the top 5. |
| R005 | no_evidence | 0/2 spans | No labelled evidence in the top 5; first match at rank 19. |
| R006 | partial_success | 3/4 spans | Evidence in the top 5, but only 3/4 labelled spans. |
| R007 | no_evidence | 0/1 spans | No labelled evidence in the top 5. |
| R009 | no_evidence | 0/3 spans | No labelled evidence in the top 5. |
| R010 | partial_success | 2/3 spans | Evidence in the top 5, but only 2/3 labelled spans. |
| R012 | no_evidence | 0/2 spans | No labelled evidence in the top 5. |
| R013 | partial_success | 1/2 spans | Evidence in the top 5, but only 1/2 labelled spans. |
| R014 | partial_success | 1/3 spans | Evidence in the top 5, but only 1/3 labelled spans. |
| R015 | no_evidence | 0/1 spans | No labelled evidence in the top 5; first match at rank 6. |
| R016 | no_evidence | 0/2 spans | No labelled evidence in the top 5; first match at rank 8. |
| R017 | no_evidence | 0/2 spans | No labelled evidence in the top 5; first match at rank 9. |
| R020 | no_evidence | 0/2 spans | No labelled evidence in the top 5; first match at rank 7. |
| R021 | partial_success | 1/3 spans | Evidence in the top 5, but only 1/3 labelled spans. |
| R022 | no_evidence | 0/2 spans | No labelled evidence in the top 5; first match at rank 32. |
| R023 | no_evidence | 0/2 spans | No labelled evidence in the top 5. |
| R028 | partial_success | 2/3 spans | Evidence in the top 5, but only 2/3 labelled spans. |
| R029 | no_evidence | 0/3 spans | No labelled evidence in the top 5; first match at rank 11. |
| R033 | no_evidence | 0/2 spans | No labelled evidence in the top 5; first match at rank 27. |
| R035 | partial_success | 1/2 spans | Evidence in the top 5, but only 1/2 labelled spans. |
| R036 | no_evidence | 0/2 spans | No labelled evidence in the top 5; first match at rank 15. |
| R037 | no_evidence | 0/1 spans | No labelled evidence in the top 5; first match at rank 13. |
| R038 | no_evidence | 0/2 spans | No labelled evidence in the top 5; first match at rank 20. |
| R039 | no_evidence | 0/3 spans | No labelled evidence in the top 5; first match at rank 11. |
| R040 | partial_success | 2/3 spans | Evidence in the top 5, but only 2/3 labelled spans. |
| R041 | partial_success | 1/3 spans | Evidence in the top 5, but only 1/3 labelled spans. |
| R043 | partial_success | 1/2 spans | Evidence in the top 5, but only 1/2 labelled spans. |
| R045 | partial_success | 1/2 spans | Evidence in the top 5, but only 1/2 labelled spans. |
| R046 | no_evidence | 0/2 spans | No labelled evidence in the top 5; first match at rank 8. |
| R049 | partial_success | 2/3 spans | Evidence in the top 5, but only 2/3 labelled spans. |
| R052 | no_evidence | 0/1 spans | No labelled evidence in the top 5; first match at rank 17. |
| R053 | partial_success | 1/3 spans | Evidence in the top 5, but only 1/3 labelled spans. |
| R054 | no_evidence | 0/2 spans | No labelled evidence in the top 5; first match at rank 11. |
| R056 | no_evidence | 0/2 spans | No labelled evidence in the top 5. |
| R057 | no_evidence | 0/3 spans | No labelled evidence in the top 5; first match at rank 13. |
| R059 | partial_success | 1/2 spans | Evidence in the top 5, but only 1/2 labelled spans. |
| R060 | no_evidence | 0/2 spans | No labelled evidence in the top 5; first match at rank 19. |
| R062 | no_evidence | 0/3 spans | No labelled evidence in the top 5; first match at rank 6. |

## Interpretation

- `N/A (0/0)` means a metric was not applicable, not a perfect score.
- Questions whose labelled evidence matches no corpus chunk are excluded from the denominators and listed as `needs_review`.
- Scores describe this fixed dataset only; there are no confidence intervals or significance tests.

Per-question rankings, relevant ranks, top chunks and coverage are in `results.json`.
