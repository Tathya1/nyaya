# Spot check: 20 single-shot answers read against their passages

Run: `results/raw/answers_openai_gpt-oss-120b_hybrid-bge-small-en-v1.5_k6_dev.jsonl`. Answers are from
openai/gpt-oss-120b (reasoning_effort low), the judge is qwen/qwen3.8-27b, the retriever is
hybrid:bge-small-en-v1.5 (k=6), and the questions come from the dev split. I picked them on purpose,
not at random: every answer the automatic metrics flagged as a wrong citation or low faithfulness,
the refusals where the gold article was in the context, 4 unanswerable questions and 2 answers with
nothing flagged (controls). The rates below describe this sample, not the whole run.

## Verdicts

| id | type | metrics said | what the text shows | verdict |
|---|---|---|---|---|
| dir-10 | direct | correct, faith 1.0 | Quotes 324(1) accurately. | correct |
| par-01 | paraphrase | correct, faith 1.0 | Matches 22(1). | correct |
| par-04 | paraphrase | precision 0.5 (cited 48A, 51A) | 51A(g) ("protect ... forests ... and wild life") is a valid second source. | correct; gold set too narrow |
| pro-22 | procedural | precision 0.5 (cited 2, 3) | Article 2 answers it; Article 3 (forming new States) is related and stated accurately. | correct; extra citation defensible |
| mul-11 | multi | precision 0.5, faith 1.0 | Accurate on certification and passage (109, 110(3)-(4)); also covers the State provisions (198, 199). Does not give the definition in 110(1), which was not retrieved. | faithful, partly off the question |
| mul-04 | multi | recall 0.33, faith 1.0 | Describes national emergency (352) correctly. 356 and 360 were not retrieved, so it misses two of the three kinds. | faithful, incomplete (retrieval) |
| pro-25 | procedural | **faith 0.0** | "at least ten years an advocate of a High Court" is 124(3)(b) almost word for word. | correct; **judge error** |
| pro-16 | procedural | **faith 0.5** | "fourteen days' notice in writing signed by not less than one-fourth of the total number of members" (61(2)(a)) supports both claims. | correct; **judge error** |
| pro-04 | procedural | faith 0.67 | Says the three-year cap applies "unless a national emergency is in operation". 356(4) says "in any case" no more than three years; the emergency condition in 356(5) governs extensions beyond one year. | **goes beyond / misreads the text**; judge right |
| mul-22 | multi | faith 0.87, precision 0.5 | Says the Delhi Assembly is barred from "entries 64-66 of the Concurrent List"; 239AA(3)(a) says entries 64-66 of the State List. Also presents 243L (which applies Part IXA, municipalities) as a general rule for Union territories with legislatures. 239A, the gold article for those, was not retrieved. | **two errors**; judge caught one (after rewording the claim) and missed the 243L overreach; it also returned one empty claim |
| par-19 | paraphrase | faith 0.0, cited 31A (gold 300A) | 300A was not retrieved. The answer turns 31A's narrow proviso (market-value compensation for land under personal cultivation within the ceiling) into a general rule that acquisition without a compensating law is void. | **wrong citation, beyond the text**; should have refused; judge right |
| par-20 | paraphrase | faith 0.5, cited 15 (gold 17) | Article 17 (untouchability) was not retrieved. Article 15 bars caste discrimination and 15(2) covers access to wells and public places, but "treating a caste as unclean ... is not permitted" is an inference. | **wrong citation, partly beyond the text**; judge right |
| mul-16 | multi | precision 0.0, faith 1.0 | Gold is 148 (CAG) and 280 (Finance Commission). It cites 149/151, which do describe the CAG's audit role (a defensible citation the gold set lacks), then answers the tax-sharing half from 274 (President's recommendation for tax Bills), which is a different question. | first half right, second half **does not answer the question** (but is faithful, so faithfulness 1.0 is correct) |
| par-28 | paraphrase | false refusal (gold 16 in context) | Only clause 16(4B)-(6) was shown; the clause that answers it, 16(3) on residence requirements, was not. | refusal is **correct for what it was shown**; retrieval miss at the clause level |
| mul-01 | multi | refusal (gold 54, 55, 61) | Answers the election half from 54 and says the shown text does not cover removal (61 was not retrieved); sets answerable=false. | reasonable partial answer, **scored as a refusal** |
| mul-14 | multi | refusal (gold 324, 330) | Same pattern: answers the reservation half from 330; 324 was not retrieved. | reasonable partial answer, **scored as a refusal** |
| una-01, una-07, una-13, una-19 | unanswerable | correct refusal | Short refusals saying the text does not contain the answer; no citations. | correct |

## What this shows

- **Wrong citations: 3 of 20** (par-19, par-20, mul-16's second half). All three happened when the gold
  article was not retrieved and the model answered from the nearest passage instead of refusing.
  There were no citations to articles outside the context, in this sample or in the whole run
  (unsupported-citation rate 0.0).
- **Answers that go beyond the text: 4 of 20** (par-19, par-20, pro-04, mul-22). These are
  misreadings or over-generalisations of passages that *were* shown, not facts from memory.
- **False refusals: none in this sample with the answer actually shown.** Across the whole run, 9 of
  the 12 refusals on answerable questions had no gold article in the context. Of the other 3, par-28
  had the article but not the relevant clause, and mul-01 and mul-14 gave correct partial answers
  marked `answerable: false`.
- **The judge made mistakes in 3 of the 13 judged answers here.** It wrongly failed two correct
  answers (pro-25, pro-16), and on mul-22 it reworded a claim before judging it, returned an empty
  claim, and missed an overreach. It correctly caught par-19, par-20, pro-04 and one mul-22 error.
  So the procedural faithfulness (0.88) is understated: two of the four procedural answers with
  faithfulness below 1 were judged wrongly. The hand-labelled agreement sample
  (`results/judge_check/`) is what should settle how far the judge can be trusted.
- **The metrics have blind spots:**
  - Citation precision and recall count a refusal as 0, so they mix "did it answer" with "did it
    cite well".
  - Partial answers marked `answerable: false` count as refusals.
  - The gold sets are narrow: valid extra citations (51A, 3, 149/151) lower precision.
  - The unanswerable questions are all current-affairs or how-to questions (tax rates, the current
    Prime Minister, passports). None is a near miss that sounds constitutional, so correct refusal
    1.0 is a weak test.
