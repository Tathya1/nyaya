# nyaya

Question answering over the Constitution of India that answers only from the text, cites the
article it used, and says so when the text does not contain the answer. Built evaluation-first:
every quality claim is a measured number on a fixed, hand-written question set.

> Status: the whole pipeline is built and tested (retrieval, grounded answers, agent mode, judge,
> API, web UI, docker compose), but only the keyword-retrieval numbers below have been measured so
> far. Dense retrieval needs embeddings computed, and the answer metrics need an LLM API key; until
> those runs are done this README reports no answer-quality numbers. Plan: [docs/PLAN.md](docs/PLAN.md).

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

## Keyword retrieval so far (dev split, 88 answerable questions)

| retriever | direct hit@1 | paraphrase hit@10 | multi recall@10 | procedural hit@1 | all hit@1 | all hit@10 | all MRR |
|---|---|---|---|---|---|---|---|
| bm25 | 0.54 | 0.53 | 0.74 | 0.76 | 0.53 | 0.82 | 0.62 |
| bm25+stem | 0.50 | 0.57 | 0.81 | 0.94 | 0.57 | 0.84 | 0.66 |
| bm25+refs | 1.00 | 0.53 | 0.74 | 0.76 | 0.66 | 0.82 | 0.71 |
| bm25+stem+refs | 1.00 | 0.57 | 0.81 | 0.94 | 0.70 | 0.84 | 0.75 |

- `+stem`: Snowball stemming ("pardon"/"pardons", "elected"/"election").
- `+refs`: articles a question names explicitly ("What does Article 21 say?") are put first. This is
  an exact lookup, so it solves the *direct* questions by construction; they test that path, not
  ranking.
- Paraphrased questions, which avoid the article's own words ("Can the police keep someone locked
  up without telling them why?" for Article 22), are where keyword search fails: 57% hit@10 at best.
  That is the gap dense retrieval (Milestone 2) has to close; the held-out `test` split stays
  untouched until the final numbers.

Per-question results, including every miss: [`results/`](results/).

## Run

```bash
pip install snowballstemmer numpy pytest
python3 -m pytest -q
python3 scripts/eval_retrieval.py --retriever bm25+stem+refs --split dev

# dense and hybrid retrieval: embed once (needs the Hugging Face hub), then evaluate
pip install sentence-transformers
python3 scripts/embed.py --model sentence-transformers/all-MiniLM-L6-v2
python3 scripts/eval_retrieval.py --retriever dense:all-MiniLM-L6-v2 --split dev
python3 scripts/eval_retrieval.py --retriever hybrid:all-MiniLM-L6-v2 --split dev

# grounded answers (any OpenAI-compatible endpoint; the key comes from the environment)
export GROQ_API_KEY=...
python3 scripts/eval_answers.py --retriever bm25+stem+refs --split dev --judge
python3 scripts/eval_answers.py --retriever bm25+stem+refs --split dev --judge --mode agent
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
