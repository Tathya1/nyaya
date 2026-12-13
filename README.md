# nyaya

Question answering over the Constitution of India that answers only from the text, cites the
article it used, and says so when the text does not contain the answer. Built evaluation-first:
every quality claim is a measured number on a fixed, hand-written question set.

> Status: Milestone 1 of 6 (corpus, keyword retrieval, question set, retrieval metrics). Plan:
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
- Corpus provenance and known gaps: [data/SOURCE.md](data/SOURCE.md).

## Run

```bash
python3 -m pytest -q
python3 scripts/eval_retrieval.py --retriever bm25 --split dev
```
