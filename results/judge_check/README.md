# Judge check

The faithfulness judge (qwen/qwen3.8-27b) splits each answer into claims and marks each one supported
or not by the cited passages. These files check its labels against independent labels. Answers are
from openai/gpt-oss-120b over hybrid:bge-small-en-v1.5, dev split.

**How the labels were made.** At the project owner's request they were made by Claude
(claude-opus-5-5) reading each claim against the cited text, with a one-line reason per claim. The
owner (Tathya Vaghasia) then reviewed every label and its reason against the cited text, on
2026-12-14, and agreed with them. So these are AI labels with a human review, not independent human
labels. `answers_..._k6_dev.csv` keeps an empty `human_supported` column in case someone labels
the sample independently (without seeing the judge's or Claude's labels).

| file | sample | claims labelled | agreement | Cohen's kappa | judge said supported, label unsupported | judge said unsupported, label supported |
|---|---|---|---|---|---|---|
| `..._k6_dev.opus.csv` | random, seed 0, 20 answers (`judge_check.py sample`) | 51 | 1.00 | 1.00 | 0 | 0 |
| `..._k6_dev.targeted.opus.csv` | the 13 judged answers from `results/spot_check.md`, chosen because the metrics flagged most of them | 47 | 0.94 | 0.64 | 0 | 3 |

- The random sample holds only one unsupported claim (by either label), so its perfect score says
  little about whether the judge ever passes an unsupported claim.
- The targeted set is biased towards hard cases on purpose. Its three disagreements are all the judge
  failing a supported claim. Two are near-verbatim quotes (pro-25, pro-16). The third is mul-22, where
  the judge silently corrected the answer's error ("Concurrent List" to "State List") before judging,
  then failed the corrected claim.
- In both sets the judge never marked a claim supported that the text does not support. Within the
  claims it extracts, its errors make faithfulness look lower, not higher.
- Claim extraction is a separate weakness that these numbers cannot see. The judge returned empty
  claims (dir-26 twice, mul-22 once; left unlabelled and excluded above). In mul-22 it never
  extracted the answer's over-general reading of Article 243L, so that error went unjudged. Errors
  like this would make faithfulness look higher.
- Scores: `python scripts/judge_check.py score <csv>`; `.agreement.json` files hold the outputs.
