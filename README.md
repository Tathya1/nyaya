# nyaya

Question answering over the Constitution of India that answers only from the text, cites the
article it used, and says so when the text does not contain the answer. Built evaluation-first:
every quality claim is a measured number on a fixed, hand-written question set.

> Status: the whole pipeline is built and tested (retrieval, grounded answers, agent mode, judge,
> API, web UI, docker compose). Measured so far: retrieval (keyword, dense, hybrid; dev and test)
> and answers (dev: single-shot with two retrievers and agent mode; test: the chosen configuration).
> Judge check: a random sample of 51 claims labelled by hand, blind to the judge (agreement 1.00). Plan: [docs/PLAN.md](docs/PLAN.md).

## What is here

- `nyaya/corpus.py`: the 465 articles (Preamble to Article 395) split into 582 citable passages;
  long articles are split at their clauses, so a passage cites "Article 22(1)-(3)".
- `nyaya/bm25.py`: Okapi BM25, dependency-free, with a tokenizer that keeps article numbers such
  as "21A" intact and keeps legally meaningful words ("not", "shall").
- `data/questions.jsonl`: 150 questions in five types (direct, paraphrased, multi-article,
  procedural/numeric, unanswerable), each answerable one tagged with the article(s) that answer it
  and a quote from each article. A test checks every quote really is in its article. One third of
  each type is held out as the `test` split.
- `nyaya/evaluation.py`, `scripts/eval_retrieval.py`: hit@k, recall@k and MRR per question type.
- `nyaya/dense.py`, `nyaya/hybrid.py`: dense retrieval over cached embeddings and reciprocal-rank
  fusion with BM25.
- `nyaya/answer.py`, `nyaya/answer_eval.py`, `nyaya/judge.py`, `scripts/eval_answers.py`: answers
  grounded in retrieved passages with article citations and refusals, scored on citation precision
  and recall, correct refusals, unsupported citations and (LLM-judged) faithfulness.
- `nyaya/agent.py`: agent mode, where the model can `search` and `get_article` (function calling)
  before answering; compared with single-shot on accuracy and on what the extra steps cost.
- `nyaya/api.py`: FastAPI service (`/search`, `/articles/{n}`, `/ask`), and `web/`: a Next.js page
  that shows each answer beside the constitutional text it was given, with cited articles marked
  and citations the model was never shown flagged.
- Corpus provenance and known gaps: [data/SOURCE.md](data/SOURCE.md).

## Retrieval

Article-level metrics over the answerable questions (`nyaya/evaluation.py`). Dense models embed the
582 passages once (`scripts/embed.py`, vectors committed under `embeddings/`); hybrid is reciprocal-rank
fusion (k = 60) of bm25+stem and the dense ranking, with explicitly named articles first.

Dev split (88 answerable questions), used to choose the retriever:

| retriever | direct hit@1 | paraphrase hit@10 | paraphrase MRR | multi recall@10 | procedural hit@1 | all hit@1 | all hit@10 | all recall@10 | all MRR |
|---|---|---|---|---|---|---|---|---|---|
| bm25 | 0.54 | 0.53 | 0.43 | 0.74 | 0.76 | 0.53 | 0.82 | 0.79 | 0.62 |
| bm25+stem | 0.50 | 0.57 | 0.43 | 0.81 | 0.94 | 0.57 | 0.84 | 0.82 | 0.66 |
| bm25+refs | 1.00 | 0.53 | 0.43 | 0.74 | 0.76 | 0.66 | 0.82 | 0.79 | 0.71 |
| bm25+stem+refs | 1.00 | 0.57 | 0.43 | 0.81 | 0.94 | 0.70 | 0.84 | 0.82 | 0.75 |
| dense:all-MiniLM-L6-v2 | 0.42 | 0.80 | 0.64 | 0.81 | 0.76 | 0.59 | 0.82 | 0.79 | 0.67 |
| dense:bge-small-en-v1.5 | 0.71 | **0.83** | **0.72** | 0.80 | 0.82 | 0.74 | **0.92** | 0.89 | 0.81 |
| hybrid:all-MiniLM-L6-v2 | 1.00 | 0.70 | 0.62 | 0.87 | 0.94 | **0.82** | 0.89 | 0.87 | **0.83** |
| hybrid:bge-small-en-v1.5 | 1.00 | 0.80 | 0.59 | **0.89** | 0.94 | 0.80 | **0.92** | **0.91** | **0.83** |

Test split (42 answerable questions), run once with the chosen retriever and the keyword baseline:

| retriever | direct hit@1 | paraphrase hit@10 | paraphrase MRR | multi recall@10 | procedural hit@1 | all hit@1 | all hit@10 | all recall@10 | all MRR |
|---|---|---|---|---|---|---|---|---|---|
| bm25+stem+refs | 1.00 | 0.67 | 0.35 | 0.88 | 0.63 | 0.55 | 0.88 | 0.86 | 0.66 |
| hybrid:bge-small-en-v1.5 | 1.00 | 0.73 | 0.49 | 0.94 | 0.75 | 0.69 | 0.90 | 0.89 | 0.78 |

- `+stem`: Snowball stemming ("pardon"/"pardons", "elected"/"election").
- `+refs`: articles a question names explicitly ("What does Article 21 say?") are put first. This is
  an exact lookup, so it solves the *direct* questions by construction; they test that path, not
  ranking. Plain dense retrieval has no such step, which is why its direct hit@1 is low.
- Paraphrased questions avoid the article's own words ("Can the police keep someone locked up
  without telling them why?" for Article 22). Dense retrieval is what fixes them: on dev, hit@10 goes
  from 0.57 (best keyword setup) to 0.83 (bge-small).
- Chosen retriever: **hybrid:bge-small-en-v1.5**. It ties dense:bge for the best dev hit@10 (0.92),
  has the best recall@10 (0.91, which matters for multi-article questions), and its MRR is within
  0.01 of hybrid:MiniLM (less than one question on 88).
- Fusion costs paraphrase ranking: RRF with BM25 drops paraphrase MRR from 0.72 (dense:bge) to 0.59,
  because BM25's wrong guesses get equal weight. A dense-first variant (dense:bge plus the explicit
  article lookup) is the obvious next experiment; it has not been run.
- all-MiniLM-L6-v2 reads at most 256 tokens, and 120 of the 582 passages are longer, so their tails
  are not embedded; bge-small reads 512 tokens, which covers every passage. bge was run without its
  optional query instruction.
- The test split is small (15 paraphrased questions; one question is 0.07 of paraphrase hit@10), so
  differences of a few points there are within noise.

Per-question results, including every miss: [`results/`](results/).

## Grounded answers (single-shot, dev split)

Answering model **openai/gpt-oss-120b** (Groq, `reasoning_effort` low, max 1500 completion tokens,
temperature 0) over the top 6 passages from **hybrid:bge-small-en-v1.5**. The faithfulness judge is
**qwen/qwen3.8-27b** (max 2000 tokens), a different model family, so the answering model does not
grade itself. (The scripts' default, llama-3.3-70b-versatile, is not available to the key used.)
102 dev questions; no parse errors, truncated replies or judge failures.

| type | n | answered | correct refusal | citation precision | citation recall | unsupported citations | faithfulness (answered) |
|---|---|---|---|---|---|---|---|
| direct | 24 | 1.00 | | 1.00 | 1.00 | 0.00 | 1.00 |
| paraphrase | 30 | 0.70 | | 0.58 | 0.63 | 0.00 | 0.93 |
| multi | 17 | 0.88 | | 0.88 | 0.80 | 0.00 | 0.99 |
| procedural | 17 | 0.94 | | 0.91 | 0.94 | 0.00 | 0.87 |
| unanswerable | 14 | | 1.00 | | | 0.00 | |
| all | 102 | 0.86 | 1.00 | 0.82 | 0.83 | 0.00 | 0.95 |

- `answered`: share of answerable questions not refused. Citation precision and recall are averaged
  over answerable questions, with a refusal scoring 0. Over the 76 questions it did answer, they are
  0.92 and 0.95.
- Unsupported citations (articles that were never in the context) are 0 on every type.
- Most refusals of answerable questions are retrieval misses: in 9 of the 12, no gold article was
  among the 6 passages. Paraphrased questions suffer most (answered 0.70).
- Faithfulness is the judge's share of supported claims, over answered questions. Refusals make no
  claims and would score 1.0; the mean including them is 0.96.
- Cost: 1341 prompt and 97 completion tokens per question on average, median 1.0 s per answer.
- A hand check of 20 answers ([results/spot_check.md](results/spot_check.md)) found that the judge
  wrongly failed two correct procedural answers, so procedural faithfulness is understated. It also
  found answers that over-generalise a passage they were shown, mostly when the right article was
  not retrieved.
- Judge check ([results/judge_check/](results/judge_check/README.md)).
  - Human labels: the author labelled a random sample of 51 claims (20 answers) against the cited
    text with the judge's column removed. The judge agreed on all 51 (kappa 1.00; 50 supported, 1
    unsupported, which both marked unsupported). The sample holds only one unsupported claim, so it
    shows the judge does not fail supported claims here more than it shows it catches unsupported ones.
  - A second, targeted set of 47 claims from the spot-checked answers was labelled by Claude Opus
    (not a person): agreement 0.94, kappa 0.64. In both sets the judge never passed a claim the text
    does not support; its errors were failing 3 supported claims.
  - The judge's other weakness is claim extraction. It sometimes returns empty claims, and it
    skipped one over-general statement entirely, so that statement was never judged.
- The 14 unanswerable questions are all current-affairs or how-to questions, so correct refusal
  1.00 is an easy test.

Same model and settings with keyword retrieval (bm25+stem+refs), all 102 dev questions:

| retriever | answered | correct refusal | citation precision | citation recall | unsupported | faithfulness (answered) | paraphrase answered | multi answered | multi citation recall |
|---|---|---|---|---|---|---|---|---|---|
| hybrid:bge-small-en-v1.5 | 0.86 | 1.00 | 0.82 | 0.83 | 0.00 | 0.95 | 0.70 | 0.88 | 0.80 |
| bm25+stem+refs | 0.81 | 1.00 | 0.78 | 0.78 | 0.00 | 0.98 | 0.63 | 0.71 | 0.67 |

- Better retrieval shows up as more questions answered, mainly paraphrased and multi-article ones.
  When it does answer, citation quality is similar: precision/recall over answered questions is
  0.92/0.95 with hybrid (76 answered) and 0.95/0.96 with BM25 (71 answered).
- Most of the faithfulness gap is judge noise, not better answers. For pro-25 and pro-16, the BM25
  run's answers say the same thing as the hybrid run's, in different words, and the judge passed
  them there while failing them in the hybrid run. pro-04 is a real difference: the BM25-run answer
  does not misread the three-year limit.

### Agent mode (dev split)

Same model, judge and retriever. The model starts from the same 6 passages and may call `search`
(5 passages) or `get_article` before calling `answer` (at most 5 tool turns), with up to 2000
completion tokens per call. All 102 dev questions:

| mode | type | answered | correct refusal | citation precision | citation recall | faithfulness (answered) | tool calls / q | prompt tokens / q |
|---|---|---|---|---|---|---|---|---|
| single-shot | all | 0.86 | 1.00 | 0.82 | 0.83 | 0.95 | 0 | 1341 |
| agent | all | 0.94 | 1.00 | 0.85 | 0.87 | 0.92 | 0.15 | 1822 |
| single-shot | paraphrase | 0.70 | | 0.58 | 0.63 | 0.93 | 0 | 1271 |
| agent | paraphrase | 0.90 | | 0.75 | 0.80 | 0.81 | 0.37 | 2301 |
| single-shot | multi | 0.88 | | 0.88 | 0.80 | 0.99 | 0 | 1372 |
| agent | multi | 0.88 | | 0.76 | 0.72 | 0.98 | 0 | 1482 |

- **Where it helps.** Agent mode helps on paraphrased questions, where first-pass retrieval misses.
  Of the 6 paraphrased questions single-shot refused and the agent answered, 5 were found with a
  `search` call and cite the gold article (par-10, 13, 28, 35, 37).
- **Where it doesn't.** It does not help where it was meant to: on multi-article questions it never
  called a tool. It answered from the first 6 passages, even when they covered only part of the
  question (mul-04 again names one kind of emergency out of three). Overall, only 12 of the 102
  questions used a tool. Multi-article recall drops because one correct single-shot answer
  (mul-05) became a parse error, not because the reasoning got worse.
- **Format failures.** gpt-oss-120b's output format is the weak point. Three answers were lost:
  par-07 was a correct, cited answer written as prose instead of a tool call, and mul-05 and pro-10
  returned empty content. Six more malformed tool calls were reported back to the model, which
  then answered. A parse error is not a refusal, so it counts as "answered" with 0 citations and,
  for par-07, faithfulness 0. Without the three parse errors, faithfulness over answered questions
  is 0.93 overall (0.84 paraphrase), and citation precision/recall over the 80 parsed answers
  is 0.93/0.95, against 0.92/0.95 over single-shot's 76 answered.
- **Cost.** 1.21 model calls, 1822 prompt and 118 completion tokens per question on average, against
  1, 1341 and 97 for single-shot (+36% prompt tokens).

### Held-out test split (final numbers)

The configuration chosen on dev, run once on the 48 test questions (42 answerable, 6 unanswerable):
agent mode, openai/gpt-oss-120b answering, hybrid:bge-small-en-v1.5 retrieval, qwen/qwen3.8-27b
judging, same settings as above.

| type | n | answered | correct refusal | citation precision | citation recall | unsupported | faithfulness (answered) |
|---|---|---|---|---|---|---|---|
| direct | 11 | 1.00 | | 1.00 | 1.00 | 0.00 | 1.00 |
| paraphrase | 15 | 0.80 | | 0.69 | 0.80 | 0.00 | 0.99 |
| multi | 8 | 1.00 | | 0.96 | 0.94 | 0.00 | 0.98 |
| procedural | 8 | 1.00 | | 1.00 | 1.00 | 0.00 | 0.88 |
| unanswerable | 6 | | 1.00 | | | 0.00 | |
| all | 48 | 0.93 | 1.00 | 0.88 | 0.92 | 0.00 | 0.97 |

- These are close to the dev numbers (answered 0.94, precision 0.85, recall 0.87). Over the 39
  answered questions, precision/recall is 0.95/0.99.
- No parse errors, truncations or judge failures. 3 malformed tool calls were reported back to the
  model and recovered.
- All 3 refusals of answerable questions are paraphrased questions whose gold article was never
  shown (par-15 even after a search), so retrieval is again the limit.
- Procedural faithfulness of 0.88 comes from one judge error. pro-24 quotes 217(2)(b) almost word
  for word and was scored 0; it is the same failure the hand check found on dev. The other two
  answers below 1.0 are fair calls: par-24 says an Ordinance lasts "until approved or lapse", which
  is not what 123(2) says, and mul-06 adds "Rajya Sabha" from outside the text.
- Cost: 1.25 model calls, 1892 prompt and 120 completion tokens per question; 7 of the 48
  questions used a tool.
- The test split is small (15 paraphrased questions; one question moves that row by 0.07).

## Run

```bash
pip install snowballstemmer numpy pytest
python3 -m pytest -q
python3 scripts/eval_retrieval.py --retriever bm25+stem+refs --split dev

# dense and hybrid retrieval: embed once (needs the Hugging Face hub), then evaluate
# (embeddings/ is committed, so this is only needed for a new model; on a CPU-only machine
#  install torch from https://download.pytorch.org/whl/cpu first to avoid the CUDA build)
pip install sentence-transformers
python3 scripts/embed.py --model BAAI/bge-small-en-v1.5
python3 scripts/eval_retrieval.py --retriever dense:bge-small-en-v1.5 --split dev
python3 scripts/eval_retrieval.py --retriever hybrid:bge-small-en-v1.5 --split dev

# grounded answers (any OpenAI-compatible endpoint; the key comes from the environment)
export GROQ_API_KEY=...
# settings used for the numbers above; rerun the same command to resume after a rate limit
python3 scripts/eval_answers.py --retriever hybrid:bge-small-en-v1.5 --split dev \
    --model openai/gpt-oss-120b --reasoning-effort low --max-tokens 1500 --agent-max-tokens 2000 \
    --judge --judge-model qwen/qwen3.8-27b --judge-max-tokens 2000 --sleep 12
# add --mode agent for agent mode
```

The app (API on :8000, UI on :3000; the key is taken from your shell, and without one the UI still
shows the retrieved passages):

```bash
export GROQ_API_KEY=...
docker compose up --build        # then open http://localhost:3000

# or without docker
pip install -e ".[api]" && uvicorn nyaya.api:app --port 8000
cd web && npm ci && npm run dev
```
