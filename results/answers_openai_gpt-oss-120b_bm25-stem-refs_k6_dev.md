# Answers (single): openai/gpt-oss-120b, retriever bm25+stem+refs, k=6, dev split

Settings: model=openai/gpt-oss-120b, judge_model=qwen/qwen3.8-27b, reasoning_effort=low, judge_reasoning_effort=None, max_tokens=1500, judge_max_tokens=2000, temperature=0

| type | n | answered | correct_refusal | citation_precision | citation_recall | any_gold_cited | unsupported_citation_rate | faithfulness | faithfulness_answered | mean_tool_calls | mean_prompt_tokens | median_seconds | parse_errors | truncated | judge_failures |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| direct | 24 | 1.0 |  | 1.0 | 1.0 | 1.0 | 0.0 | 1.0 | 1.0 | 0.0 | 1227 | 1.15 | 0 | 0 | 0 |
| paraphrase | 30 | 0.6333 |  | 0.55 | 0.5667 | 0.5667 | 0.0 | 0.95 | 0.9211 | 0.0 | 1351 | 1.42 | 0 | 0 | 0 |
| multi | 17 | 0.7059 |  | 0.7059 | 0.6667 | 0.7647 | 0.0 | 0.9961 | 0.9944 | 0.0 | 1367 | 0.98 | 0 | 0 | 0 |
| procedural | 17 | 0.9412 |  | 0.9412 | 0.9412 | 0.9412 | 0.0 | 1.0 | 1.0 | 0.0 | 1485 | 0.75 | 0 | 0 | 0 |
| unanswerable | 14 |  | 1.0 |  |  |  | 0.0 | 1.0 |  | 0.0 | 1342 | 0.9 | 0 | 0 | 0 |
| all | 102 | 0.8068 | 1.0 | 0.7784 | 0.7765 | 0.7955 | 0.0 | 0.9846 | 0.9779 | 0.0 | 1345 | 1.01 | 0 | 0 | 0 |
