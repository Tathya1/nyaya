#!/usr/bin/env python3
"""Generates answers for the question set, scores citations and refusals, and (optionally) judges
faithfulness. Every model reply is appended to results/raw/<run>.jsonl as it arrives, so a run that
hits a rate limit can be resumed and the scores can be recomputed without calling the model again.

    export GROQ_API_KEY=...        # never put keys in files
    python3 scripts/eval_answers.py --retriever bm25+stem+refs --split dev \
        --base-url https://api.groq.com/openai/v1 --model llama-3.3-70b-versatile --judge

    # a reasoning model answering, a model from another family judging (each has its own quota)
    python3 scripts/eval_answers.py --retriever hybrid:bge-small-en-v1.5 --split dev \
        --model openai/gpt-oss-120b --reasoning-effort low --max-tokens 1500 --agent-max-tokens 2000 \
        --judge --judge-model qwen/qwen3.8-27b --judge-max-tokens 2000

If a per-day quota runs out the script stops (exit code 3); rerun the same command later to resume.
"""
import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_retrieval import make_retriever  # noqa: E402
from nyaya.agent import answer_with_agent  # noqa: E402
from nyaya.answer import Answer, answer_question  # noqa: E402
from nyaya.answer_eval import score_answer, summarize  # noqa: E402
from nyaya.corpus import build_passages, load_articles  # noqa: E402
from nyaya.evaluation import load_questions  # noqa: E402
from nyaya.judge import judge  # noqa: E402
from nyaya.llm import DailyLimitError, OpenAICompatibleClient  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--retriever", default="bm25+stem+refs")
    ap.add_argument("--split", default="dev", choices=["dev", "test", "all"])
    ap.add_argument("--base-url", default="https://api.groq.com/openai/v1")
    ap.add_argument("--model", default="llama-3.3-70b-versatile")
    ap.add_argument("--key-env", default="GROQ_API_KEY")
    ap.add_argument("--k", type=int, default=6, help="passages given to the model")
    ap.add_argument("--mode", default="single", choices=["single", "agent"],
                    help="single: one call over the top-k passages; agent: may search / fetch articles first")
    ap.add_argument("--max-steps", type=int, default=5, help="agent mode: tool-using turns before it must answer")
    ap.add_argument("--judge", action="store_true", help="also score faithfulness with an LLM judge")
    ap.add_argument("--judge-model", default=None, help="defaults to --model")
    ap.add_argument("--sleep", type=float, default=0.0, help="seconds between calls (free-tier rate limits)")
    ap.add_argument("--max-tokens", type=int, default=600, help="completion cap for single-shot answers")
    ap.add_argument("--agent-max-tokens", type=int, default=700, help="completion cap per agent-mode model call")
    ap.add_argument("--judge-max-tokens", type=int, default=800, help="completion cap for the judge")
    ap.add_argument("--reasoning-effort", default=None, help="sent as reasoning_effort to the answering model (e.g. low)")
    ap.add_argument("--judge-reasoning-effort", default=None, help="sent as reasoning_effort to the judge model")
    ap.add_argument("--limit", type=int, default=0, help="only the first N questions of the split (smoke test)")
    ap.add_argument("--ids", default="", help="comma-separated question ids to run (smoke test)")
    a = ap.parse_args()

    passages = build_passages(load_articles())
    by_id = {p.id: p for p in passages}
    retriever = make_retriever(a.retriever, passages)
    effort = lambda e: {"reasoning_effort": e} if e else None  # noqa: E731
    client = OpenAICompatibleClient(a.base_url, a.model, key_env=a.key_env, retries=6, extra_body=effort(a.reasoning_effort))
    judge_client = OpenAICompatibleClient(a.base_url, a.judge_model or a.model, key_env=a.key_env, retries=6,
                                          extra_body=effort(a.judge_reasoning_effort))
    settings = {"model": a.model, "judge_model": (a.judge_model or a.model) if a.judge else None,
                "reasoning_effort": a.reasoning_effort, "judge_reasoning_effort": a.judge_reasoning_effort,
                "max_tokens": a.agent_max_tokens if a.mode == "agent" else a.max_tokens,
                "judge_max_tokens": a.judge_max_tokens if a.judge else None, "temperature": 0}
    run = f"answers_{a.model.replace('/', '_')}_{a.retriever.replace('+', '-').replace(':', '-')}_k{a.k}_{a.split}" + ("_agent" if a.mode == "agent" else "")
    raw = ROOT / "results" / "raw" / f"{run}.jsonl"
    raw.parent.mkdir(parents=True, exist_ok=True)
    done = {}
    if raw.exists():
        for line in raw.open():
            r = json.loads(line)
            done[r["id"]] = r

    questions = load_questions(split=a.split)
    if a.limit:
        questions = questions[:a.limit]  # smoke test; replies land in the same cache as the full run
    if a.ids:
        want = set(a.ids.split(","))
        questions = [q for q in questions if q.id in want]
    try:
        run_questions(a, questions, done, raw, retriever, passages, by_id, client, judge_client, settings)
    except DailyLimitError as e:
        n = sum(q.id in done and (not a.judge or "faithfulness" in done[q.id]) for q in questions)
        print(f"\nDaily limit reached after {n}/{len(questions)} questions; rerun the same command to resume.\n{e}")
        sys.exit(3)
    report(a, questions, done, run, settings)


def run_questions(a, questions, done, raw, retriever, passages, by_id, client, judge_client, settings):
    with raw.open("a") as out:
        for q in questions:
            if q.id in done and (not a.judge or "faithfulness" in done[q.id]):
                continue
            rec = done.get(q.id)
            if rec is None:
                if a.mode == "agent":
                    ans = answer_with_agent(q.question, retriever, passages, client, k=a.k, max_steps=a.max_steps,
                                            max_tokens=a.agent_max_tokens)
                else:
                    ans = answer_question(q.question, retriever, client, k=a.k, max_tokens=a.max_tokens)
                rec = {"id": q.id, **dataclasses.asdict(ans), "settings": settings}
            if a.judge and "faithfulness" not in rec:
                ans_obj = Answer(**{k: rec[k] for k in Answer.__dataclass_fields__ if k in rec})
                cited_ctx = [by_id[i] for i in ans_obj.context if by_id[i].article in set(ans_obj.citations)]
                claims, faith = (judge(judge_client, ans_obj.answer, cited_ctx, max_tokens=a.judge_max_tokens)
                                 if not ans_obj.refused else ([], 1.0))
                rec["judge_claims"], rec["faithfulness"] = claims, faith
                rec["judge_model"] = settings["judge_model"]
            out.write(json.dumps(rec) + "\n")
            out.flush()
            done[q.id] = rec
            print(f"{q.id}: refused={rec['answerable'] is False} cited={rec['citations']}"
                  + (f" faithfulness={rec.get('faithfulness')}" if a.judge else ""), flush=True)
            if a.sleep:
                time.sleep(a.sleep)


def report(a, questions, done, run, settings):
    records = []
    for q in questions:
        rec = done[q.id]
        ans = Answer(**{k: rec[k] for k in Answer.__dataclass_fields__ if k in rec})
        s = score_answer(q, ans)
        if "faithfulness" in rec:
            s["faithfulness"] = rec["faithfulness"]
        s["prompt_tokens"], s["completion_tokens"], s["seconds"] = ans.prompt_tokens, ans.completion_tokens, ans.total_seconds
        s["steps"], s["tools_used"] = ans.steps, sum(c.get("tool") in ("search", "get_article") for c in ans.tool_calls)
        s["truncated"] = ans.finish_reason == "length"
        s["invalid_tool_calls"] = sum(c.get("tool") == "invalid_call" for c in ans.tool_calls)
        s["judge_failed"] = "faithfulness" in rec and rec["faithfulness"] is None
        records.append(s)
    summary = summarize(records)
    for t in summary:
        rs = records if t == "all" else [r for r in records if r["type"] == t]
        f = [r["faithfulness"] for r in rs if r.get("faithfulness") is not None]
        if f:
            summary[t]["faithfulness"] = round(sum(f) / len(f), 4)
        # Refusals score 1.0 (no claims), which inflates the mean; this one counts answers only.
        fa = [r["faithfulness"] for r in rs if r.get("faithfulness") is not None and not r["refused"]]
        if fa:
            summary[t]["faithfulness_answered"] = round(sum(fa) / len(fa), 4)
        summary[t]["truncated"] = sum(r["truncated"] for r in rs)
        summary[t]["invalid_tool_calls"] = sum(r["invalid_tool_calls"] for r in rs)
        summary[t]["judge_failures"] = sum(r["judge_failed"] for r in rs)
        summary[t]["mean_tool_calls"] = round(sum(r["tools_used"] for r in rs) / len(rs), 2) if rs else None
        summary[t]["mean_prompt_tokens"] = round(sum(r["prompt_tokens"] for r in rs) / len(rs)) if rs else None
        summary[t]["median_seconds"] = round(sorted(r["seconds"] for r in rs)[len(rs) // 2], 2) if rs else None
    (ROOT / "results" / f"{run}.json").write_text(json.dumps({**settings, "retriever": a.retriever, "k": a.k, "mode": a.mode,
                                                             "split": a.split, "summary": summary, "questions": records}, indent=1))
    cols = ["n", "answered", "correct_refusal", "citation_precision", "citation_recall", "any_gold_cited",
            "unsupported_citation_rate", "faithfulness", "faithfulness_answered", "mean_tool_calls", "mean_prompt_tokens",
            "median_seconds", "parse_errors", "truncated", "judge_failures"] + (["invalid_tool_calls"] if a.mode == "agent" else [])
    lines = [f"# Answers ({a.mode}): {a.model}, retriever {a.retriever}, k={a.k}, {a.split} split", "",
             "Settings: " + ", ".join(f"{k}={v}" for k, v in settings.items()), "",
             "| type | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for t, s in summary.items():
        lines.append(f"| {t} | " + " | ".join(str(s.get(c, "")) for c in cols) + " |")
    (ROOT / "results" / f"{run}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
