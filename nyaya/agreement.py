"""Agreement between the LLM judge and a human on claim-level "supported" labels.

Raw agreement alone flatters a judge when most claims are supported (a judge that always says
"supported" agrees 90% of the time if 90% are), so Cohen's kappa is reported with it, together
with the confusion counts, which show the failure that matters most here: claims the judge passed
that a human found unsupported.
"""
from __future__ import annotations


def cohen_kappa(a: list[bool], b: list[bool]) -> float | None:
    """Cohen's kappa for two binary raters. None when undefined (no items, or both raters
    constant and identical so that chance agreement is 1)."""
    n = len(a)
    if n == 0 or n != len(b):
        return None
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    if pe == 1:
        return None
    return (po - pe) / (1 - pe)


def judge_agreement(judge: list[bool], human: list[bool]) -> dict:
    n = len(judge)
    both_yes = sum(j and h for j, h in zip(judge, human))
    both_no = sum((not j) and (not h) for j, h in zip(judge, human))
    judge_only = sum(j and not h for j, h in zip(judge, human))   # judge passed, human did not
    human_only = sum(h and not j for j, h in zip(judge, human))   # judge failed a supported claim
    k = cohen_kappa(judge, human)
    return {
        "claims": n,
        "agreement": round((both_yes + both_no) / n, 4) if n else None,
        "kappa": round(k, 4) if k is not None else None,
        "both_supported": both_yes,
        "both_unsupported": both_no,
        "judge_supported_human_not": judge_only,
        "human_supported_judge_not": human_only,
    }
