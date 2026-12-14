# Retrieval: dense:bge-small-en-v1.5, dev split

582 passages; article-level metrics (see nyaya/evaluation.py).

| type | n | hit@1 | hit@3 | hit@5 | hit@10 | recall@10 | mrr |
|---|---|---|---|---|---|---|---|
| direct | 24 | 0.7083 | 0.9167 | 0.9583 | 0.9583 | 0.9583 | 0.816 |
| paraphrase | 30 | 0.6667 | 0.7333 | 0.8333 | 0.8333 | 0.8333 | 0.7178 |
| multi | 17 | 0.8235 | 0.9412 | 0.9412 | 0.9412 | 0.8039 | 0.8824 |
| procedural | 17 | 0.8235 | 1.0 | 1.0 | 1.0 | 1.0 | 0.902 |
| all | 88 | 0.7386 | 0.875 | 0.9205 | 0.9205 | 0.8939 | 0.8119 |

Questions with no gold article in the top 10: 7
- dir-20: gold ['25'], got ['31B', '193', '104', '251', '21']
- par-11: gold ['19'], got ['43A', '43', '243ZS', '243L', '243ZB']
- par-14: gold ['39'], got ['106', '195', '97', '290', '284']
- par-20: gold ['17'], got ['51A', '338', '15', '29', '243D']
- par-31: gold ['61'], got ['317', '90', '356', '50', '363A']
- par-37: gold ['64'], got ['101', '85', '344', '75', '99']
- mul-16: gold ['148', '280'], got ['150', '151', '243ZM', '322', '149']
