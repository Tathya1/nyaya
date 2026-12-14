# Retrieval: bm25+stem+refs, test split

582 passages; article-level metrics (see nyaya/evaluation.py).

| type | n | hit@1 | hit@3 | hit@5 | hit@10 | recall@10 | mrr |
|---|---|---|---|---|---|---|---|
| direct | 11 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| paraphrase | 15 | 0.2 | 0.5333 | 0.5333 | 0.6667 | 0.6667 | 0.3519 |
| multi | 8 | 0.5 | 1.0 | 1.0 | 1.0 | 0.875 | 0.7292 |
| procedural | 8 | 0.625 | 0.75 | 0.875 | 1.0 | 1.0 | 0.7158 |
| all | 42 | 0.5476 | 0.7857 | 0.8095 | 0.881 | 0.8571 | 0.6628 |

Questions with no gold article in the top 10: 5
- par-06: gold ['356'], got ['243ZR', '293', '37', '235', '243ZH']
- par-15: gold ['23'], got ['97', '112', '106', '186', '195']
- par-21: gold ['148', '149'], got ['284', '283', '266', '243ZR', '110']
- par-33: gold ['84'], got ['171', '41', '327', '66', '54']
- par-36: gold ['65'], got ['91', '316', '95', '180', '184']
