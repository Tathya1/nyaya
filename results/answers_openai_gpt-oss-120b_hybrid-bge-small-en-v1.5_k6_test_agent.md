# Answers (agent): openai/gpt-oss-120b, retriever hybrid:bge-small-en-v1.5, k=6, test split

Settings: model=openai/gpt-oss-120b, judge_model=qwen/qwen3.8-27b, reasoning_effort=low, judge_reasoning_effort=None, max_tokens=2000, judge_max_tokens=2000, temperature=0

| type | n | answered | correct_refusal | citation_precision | citation_recall | any_gold_cited | unsupported_citation_rate | faithfulness | faithfulness_answered | mean_tool_calls | mean_prompt_tokens | median_seconds | parse_errors | truncated | judge_failures | invalid_tool_calls |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| direct | 11 | 1.0 |  | 1.0 | 1.0 | 1.0 | 0.0 | 1.0 | 1.0 | 0.0 | 1277 | 1.06 | 0 | 0 | 0 | 0 |
| paraphrase | 15 | 0.8 |  | 0.6889 | 0.8 | 0.8 | 0.0 | 0.9889 | 0.9861 | 0.33 | 2325 | 0.91 | 0 | 0 | 0 | 2 |
| multi | 8 | 1.0 |  | 0.9583 | 0.9375 | 1.0 | 0.0 | 0.9792 | 0.9792 | 0.12 | 1756 | 0.96 | 0 | 0 | 0 | 1 |
| procedural | 8 | 1.0 |  | 1.0 | 1.0 | 1.0 | 0.0 | 0.875 | 0.875 | 0.0 | 1554 | 0.99 | 0 | 0 | 0 | 0 |
| unanswerable | 6 |  | 1.0 |  |  |  | 0.0 | 1.0 |  | 0.5 | 2570 | 1.74 | 0 | 0 | 0 | 0 |
| all | 48 | 0.9286 | 1.0 | 0.881 | 0.9167 | 0.9286 | 0.0 | 0.9722 | 0.9658 | 0.19 | 1892 | 0.98 | 0 | 0 | 0 | 3 |
