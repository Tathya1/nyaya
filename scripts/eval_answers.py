#!/usr/bin/env python3
"""Generates answers for the question set, scores citations and refusals, and (optionally) judges
faithfulness. Every model reply is appended to results/raw/<run>.jsonl as it arrives, so a run that
hits a rate limit can be resumed and the scores can be recomputed without calling the model again.

    export GROQ_API_KEY=...        # never put keys in files
    python3 scripts/eval_answers.py --retriever bm25+stem+refs --split dev \
        --base-url https://api.groq.com/openai/v1 --model llama-3.3-70b-versatile --judge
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
from nyaya.llm import OpenAICompatibleClient  # noqa: E402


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
    a = ap.parse_args()

    passages = build_passages(load_articles())
    by_id = {p.id: p for p in passages}
    retriever = make_retriever(a.retriever, passages)
    client = OpenAICompatibleClient(a.base_url, a.model, key_env=a.key_env)
    judge_client = OpenAICompatibleClient(a.base_url, a.judge_model or a.model, key_env=a.key_env)
    run = f"answers_{a.model.replace('/', '_')}_{a.retriever.replace('+', '-').replace(':', '-')}_k{a.k}_{a.split}" + ("_agent" if a.mode == "agent" else "")
    raw = ROOT / "results" / "raw" / f"{run}.jsonl"
    raw.parent.mkdir(parents=True, exist_ok=True)
    done = {}
    if raw.exists():
        for line in raw.open():
            r = json.loads(line)
            done[r["id"]] = r

    questions = load_questions(split=a.split)
    with raw.open("a") as out:
        for q in questions:
            if q.id in done and (not a.judge or "faithfulness" in done[q.id]):
                continue
            rec = done.get(q.id)
            if rec is None:
                if a.mode == "agent":
                    ans = answer_with_agent(q.question, retriever, passages, client, k=a.k, max_steps=a.max_steps)
                else:
                    ans = answer_question(q.question, retriever, client, k=a.k)
                rec = {"id": q.id, **dataclasses.asdict(ans)}
            if a.judge and "faithfulness" not in rec:
                ans_obj = Answer(**{k: rec[k] for k in Answer.__dataclass_fields__ if k in rec})
                cited_ctx = [by_id[i] for i in ans_obj.context if by_id[i].article in set(ans_obj.citations)]
                claims, faith = judge(judge_client, ans_obj.answer, cited_ctx) if not ans_obj.refused else ([], 1.0)
                rec["judge_claims"], rec["faithfulness"] = claims, faith
            out.write(json.dumps(rec) + "\n")
            out.flush()
            done[q.id] = rec
            print(f"{q.id}: refused={rec['answerable'] is False} cited={rec['citations']}"
                  + (f" faithfulness={rec.get('faithfulness')}" if a.judge else ""), flush=True)
            if a.sleep:
                time.sleep(a.sleep)

    records = []
    for q in questions:
        rec = done[q.id]
        ans = Answer(**{k: rec[k] for k in Answer.__dataclass_fields__ if k in rec})
        s = score_answer(q, ans)
        if "faithfulness" in rec:
            s["faithfulness"] = rec["faithfulness"]
        s["prompt_tokens"], s["completion_tokens"], s["seconds"] = ans.prompt_tokens, ans.completion_tokens, ans.total_seconds
        s["steps"], s["tools_used"] = ans.steps, sum(c.get("tool") in ("search", "get_article") for c in ans.tool_calls)
        records.append(s)
    summary = summarize(records)
    for t in summary:
        rs = records if t == "all" else [r for r in records if r["type"] == t]
        f = [r["faithfulness"] for r in rs if r.get("faithfulness") is not None]
        if f:
            summary[t]["faithfulness"] = round(sum(f) / len(f), 4)
        summary[t]["mean_tool_calls"] = round(sum(r["tools_used"] for r in rs) / len(rs), 2) if rs else None
        summary[t]["mean_prompt_tokens"] = round(sum(r["prompt_tokens"] for r in rs) / len(rs)) if rs else None
        summary[t]["median_seconds"] = round(sorted(r["seconds"] for r in rs)[len(rs) // 2], 2) if rs else None
    (ROOT / "results" / f"{run}.json").write_text(json.dumps({"model": a.model, "retriever": a.retriever, "k": a.k, "mode": a.mode,
                                                             "split": a.split, "summary": summary, "questions": records}, indent=1))
    cols = ["n", "answered", "correct_refusal", "citation_precision", "citation_recall", "any_gold_cited",
            "unsupported_citation_rate", "faithfulness", "mean_tool_calls", "mean_prompt_tokens", "median_seconds"]
    lines = [f"# Answers ({a.mode}): {a.model}, retriever {a.retriever}, k={a.k}, {a.split} split", "",
             "| type | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for t, s in summary.items():
        lines.append(f"| {t} | " + " | ".join(str(s.get(c, "")) for c in cols) + " |")
    (ROOT / "results" / f"{run}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
