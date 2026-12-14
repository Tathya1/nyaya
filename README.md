# nyaya

Question answering over the Constitution of India that answers only from the text, cites the
article it used, and says so when the text does not contain the answer. Built evaluation-first:
every quality claim is a measured number on a fixed, hand-written question set.

> Status: the whole pipeline is built and tested (retrieval, grounded answers, agent mode, judge,
> API, web UI, docker compose). Retrieval (keyword, dense, hybrid) is measured below; answer-quality
> numbers are reported only once they have been measured with a real model. Plan:
> [docs/PLAN.md](docs/PLAN.md).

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
