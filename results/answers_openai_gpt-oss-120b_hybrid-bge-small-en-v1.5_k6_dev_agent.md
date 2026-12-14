# Answers (agent): openai/gpt-oss-120b, retriever hybrid:bge-small-en-v1.5, k=6, dev split

Settings: model=openai/gpt-oss-120b, judge_model=qwen/qwen3.8-27b, reasoning_effort=low, judge_reasoning_effort=None, max_tokens=2000, judge_max_tokens=2000, temperature=0

| type | n | answered | correct_refusal | citation_precision | citation_recall | any_gold_cited | unsupported_citation_rate | faithfulness | faithfulness_answered | mean_tool_calls | mean_prompt_tokens | median_seconds | parse_errors | truncated | judge_failures | invalid_tool_calls |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| direct | 24 | 1.0 |  | 1.0 | 1.0 | 1.0 | 0.0 | 1.0 | 1.0 | 0.0 | 1335 | 0.91 | 0 | 0 | 0 | 0 |
| paraphrase | 30 | 0.9 |  | 0.75 | 0.8 | 0.8 | 0.0 | 0.8266 | 0.8073 | 0.37 | 2301 | 1.1 | 1 | 0 | 0 | 4 |
| multi | 17 | 0.8824 |  | 0.7647 | 0.7157 | 0.8235 | 0.0 | 0.9853 | 0.9833 | 0.0 | 1482 | 1.35 | 1 | 0 | 0 | 1 |
| procedural | 17 | 1.0 |  | 0.9118 | 0.9412 | 0.9412 | 0.0 | 0.9118 | 0.9118 | 0.12 | 1937 | 0.93 | 1 | 0 | 0 | 1 |
| unanswerable | 14 |  | 1.0 |  |  |  | 0.0 | 1.0 |  | 0.14 | 1902 | 0.96 | 0 | 0 | 0 | 0 |
| all | 102 | 0.9432 | 1.0 | 0.8523 | 0.8655 | 0.8864 | 0.0 | 0.9318 | 0.9162 | 0.15 | 1822 | 1.03 | 3 | 0 | 0 | 6 |
