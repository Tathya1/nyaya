# Retrieval: hybrid:bge-small-en-v1.5, dev split

582 passages; article-level metrics (see nyaya/evaluation.py).

| type | n | hit@1 | hit@3 | hit@5 | hit@10 | recall@10 | mrr |
|---|---|---|---|---|---|---|---|
| direct | 24 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| paraphrase | 30 | 0.5333 | 0.6 | 0.6667 | 0.8 | 0.8 | 0.5925 |
| multi | 17 | 0.8235 | 0.9412 | 0.9412 | 0.9412 | 0.8922 | 0.8725 |
| procedural | 17 | 0.9412 | 0.9412 | 1.0 | 1.0 | 1.0 | 0.9559 |
| all | 88 | 0.7955 | 0.8409 | 0.875 | 0.9205 | 0.911 | 0.8279 |

Questions with no gold article in the top 10: 7
- par-07: gold ['324'], got ['171', '164', '326', '55', '170']
- par-11: gold ['19'], got ['43A', '43', '298', '289', '150']
- par-19: gold ['300A'], got ['31A', '371A', '371G', '18', '293']
- par-20: gold ['17'], got ['46', '338', '334', '330', '15']
- par-31: gold ['61'], got ['317', '92', '90', '392', '311']
- par-37: gold ['64'], got ['75', '101', '105', '100', '85']
- mul-16: gold ['148', '280'], got ['243ZM', '151', '149', '243Z', '150']
