# Judge check

The faithfulness judge (qwen/qwen3.8-27b) splits each answer into claims and marks each one supported
or not by the cited passages. These files check its labels against independent labels. Answers are
from openai/gpt-oss-120b over hybrid:bge-small-en-v1.5, dev split.

**Who labelled what.**
- `answers_..._k6_dev.csv`: **human labels.** The author (Tathya Vaghasia) labelled the random
  sample on 2026-12-14, reading each claim against the cited text with the `judge_supported` column
  removed, and put the column back only after labelling.
- `*.opus.csv`: labels made by Claude (claude-opus-5-5) with a one-line reason per claim; the
  random-sample ones were also reviewed by the author. The targeted set has Claude's labels only.

| file | sample | labeller | claims labelled | agreement | Cohen's kappa | judge said supported, label unsupported | judge said unsupported, label supported |
|---|---|---|---|---|---|---|---|
| `..._k6_dev.csv` | random, seed 0, 20 answers (`judge_check.py sample`) | human, blind to the judge | 51 | 1.00 | 1.00 | 0 | 0 |
| `..._k6_dev.opus.csv` | the same random sample | Claude Opus | 51 | 1.00 | 1.00 | 0 | 0 |
| `..._k6_dev.targeted.opus.csv` | the 13 judged answers from `results/spot_check.md`, chosen because the metrics flagged most of them | Claude Opus | 47 | 0.94 | 0.64 | 0 | 3 |

The human and Claude labels of the random sample are identical on every scored claim.

- The random sample holds only one unsupported claim (by either label), so its perfect score says
  little about whether the judge ever passes an unsupported claim.
- The targeted set is biased towards hard cases on purpose. Its three disagreements are all the judge
  failing a supported claim. Two are near-verbatim quotes (pro-25, pro-16). The third is mul-22, where
  the judge silently corrected the answer's error ("Concurrent List" to "State List") before judging,
  then failed the corrected claim.
- In both sets the judge never marked a claim supported that the text does not support. Within the
  claims it extracts, its errors make faithfulness look lower, not higher.
- Claim extraction is a separate weakness that these numbers cannot see. The judge returned empty
  claims (dir-26 twice, mul-22 once). `judge_check.py score` skips empty claims, so they are
  excluded from every row above. In mul-22 it never
  extracted the answer's over-general reading of Article 243L, so that error went unjudged. Errors
  like this would make faithfulness look higher.
- Scores: `python scripts/judge_check.py score <csv>`; `.agreement.json` files hold the outputs.
