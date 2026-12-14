# Answers (single): openai/gpt-oss-120b, retriever hybrid:bge-small-en-v1.5, k=6, dev split

Settings: model=openai/gpt-oss-120b, judge_model=qwen/qwen3.8-27b, reasoning_effort=low, judge_reasoning_effort=None, max_tokens=1500, judge_max_tokens=2000, temperature=0

| type | n | answered | correct_refusal | citation_precision | citation_recall | any_gold_cited | unsupported_citation_rate | faithfulness | faithfulness_answered | mean_tool_calls | mean_prompt_tokens | median_seconds | parse_errors | truncated | judge_failures |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| direct | 24 | 1.0 |  | 1.0 | 1.0 | 1.0 | 0.0 | 1.0 | 1.0 | 0.0 | 1227 | 0.76 | 0 | 0 | 0 |
| paraphrase | 30 | 0.7 |  | 0.5833 | 0.6333 | 0.6333 | 0.0 | 0.95 | 0.9286 | 0.0 | 1271 | 0.94 | 0 | 0 | 0 |
| multi | 17 | 0.8824 |  | 0.8824 | 0.8039 | 0.9412 | 0.0 | 0.9922 | 0.9911 | 0.0 | 1372 | 1.4 | 0 | 0 | 0 |
| procedural | 17 | 0.9412 |  | 0.9118 | 0.9412 | 0.9412 | 0.0 | 0.8775 | 0.8698 | 0.0 | 1474 | 1.91 | 0 | 0 | 0 |
| unanswerable | 14 |  | 1.0 |  |  |  | 0.0 | 1.0 |  | 0.0 | 1486 | 1.0 | 0 | 0 | 0 |
| all | 102 | 0.8636 | 1.0 | 0.8182 | 0.8258 | 0.8523 | 0.0 | 0.9636 | 0.9511 | 0.0 | 1341 | 1.0 | 0 | 0 | 0 |
