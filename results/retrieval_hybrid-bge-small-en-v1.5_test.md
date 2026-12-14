# Retrieval: hybrid:bge-small-en-v1.5, test split

582 passages; article-level metrics (see nyaya/evaluation.py).

| type | n | hit@1 | hit@3 | hit@5 | hit@10 | recall@10 | mrr |
|---|---|---|---|---|---|---|---|
| direct | 11 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| paraphrase | 15 | 0.3333 | 0.6 | 0.6667 | 0.7333 | 0.7333 | 0.4929 |
| multi | 8 | 0.875 | 1.0 | 1.0 | 1.0 | 0.9375 | 0.9375 |
| procedural | 8 | 0.75 | 1.0 | 1.0 | 1.0 | 1.0 | 0.8542 |
| all | 42 | 0.6905 | 0.8571 | 0.881 | 0.9048 | 0.8929 | 0.7792 |

Questions with no gold article in the top 10: 4
- par-06: gold ['356'], got ['293', '257', '37', '371E', '31C']
- par-15: gold ['23'], got ['331', '109', '113', '366', '97']
- par-21: gold ['148', '149'], got ['283', '284', '266', '110', '109']
- par-36: gold ['65'], got ['91', '223', '95', '126', '184']
