# Corpus source

`constitution_of_india.json`: the Constitution of India as 465 entries (Preamble = article 0, then
articles 1-395 including lettered ones such as 21A, 243ZT, 394A), each with `article`, `title` and
`description`.

- From: https://github.com/civictech-India/constitution-of-india (`constitution_of_india.json`),
  commit `48871da69fd03cf2f85aa845f0f99da815adf17b`, downloaded 2026-12-14. Unmodified here;
  normalisation (e.g. the id "239 A A" -> "239AA", non-breaking spaces) happens in `nyaya/corpus.py`.
- The text of an Act of Parliament may be reproduced in India (Copyright Act, 1957, s. 52(1)(q)).
- Not included: the Schedules.
- Currency: the dataset does not say which amendment it is current to, and it mixes versions:
  Article 21A (added in 2002) is present, but Article 45 still has its original 1950 wording, and
  Article 370 its pre-2019 text. Answers describe this text, not the law in force today.
- Gaps: article numbers 232, 242, 259, 272, 278, 291, 306, 314, 362 and 379-391 are absent, which
  matches their repeal; **Article 320 (functions of Public Service Commissions) is also absent, although
  it is in force**: a gap in the dataset. The question set avoids it.
