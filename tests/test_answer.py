import json

from nyaya.answer import answer_question, build_messages, normalize_citation, parse_reply
from nyaya.corpus import Passage
from nyaya.llm import Completion


def test_parse_reply_variants():
    r = parse_reply('{"answerable": true, "answer": "x", "citations": ["Article 22(1)", "21a", 14]}')
    assert r["citations"] == ["22", "21A", "14"] and r["answerable"] is True
    assert parse_reply('```json\n{"answerable": false, "answer": "no", "citations": []}\n```')["answerable"] is False
    assert parse_reply('Sure! {"answerable": true, "answer": "y", "citations": "Preamble"} hope it helps')["citations"] == ["0"]
    bad = parse_reply("I think the answer is 42")
    assert bad["parse_error"] and bad["answerable"] is None


def test_normalize_citation():
    assert normalize_citation("Art. 243ZT") == "243ZT"
    assert normalize_citation("Article 21") == "21"
    assert normalize_citation("[1]") is None and normalize_citation("[ 3 ]") is None  # excerpt labels


def test_raw_citations_are_kept():
    r = parse_reply('{"answerable": true, "answer": "x", "citations": ["[1]", "Article 21"]}')
    assert r["citations"] == ["21"] and r["raw_citations"] == ["[1]", "Article 21"]
    assert normalize_citation("the Preamble") is None or normalize_citation("Preamble") == "0"


class FakeClient:
    model = "fake"

    def __init__(self, reply):
        self.reply, self.seen = reply, None

    def complete(self, messages, json_mode=False, max_tokens=600):
        self.seen = messages
        return Completion(json.dumps(self.reply), 100, 20, 0.01)


class FakeRetriever:
    name = "fake"

    def __init__(self, ps):
        self.ps = ps

    def search(self, q, k):
        return [(p, 1.0) for p in self.ps[:k]]


def test_answer_marks_citations_outside_the_context_as_unsupported():
    ps = [Passage("22.1-3", "22", "(1)-(3)", "Protection against arrest", "(1) No person who is arrested ...")]
    client = FakeClient({"answerable": True, "answer": "Within 24 hours.", "citations": ["22", "21"]})
    a = answer_question("When must an arrested person see a magistrate?", FakeRetriever(ps), client)
    assert a.citations == ["22", "21"] and a.unsupported_citations == ["21"]
    assert a.context == ["22.1-3"] and not a.refused
    user = client.seen[1]["content"]
    assert "Article 22(1)-(3) - Protection against arrest" in user and "[1]" not in user


def test_refusal_is_recorded():
    client = FakeClient({"answerable": False, "answer": "The provided text does not say.", "citations": []})
    a = answer_question("Who is the Prime Minister?", FakeRetriever([]), client)
    assert a.refused and a.citations == []


def test_prompt_forbids_outside_knowledge():
    msgs = build_messages("q", [])
    assert "ONLY" in msgs[0]["content"] and "JSON" in msgs[0]["content"]


def test_answer_scoring_and_summary():
    from nyaya.answer import Answer
    from nyaya.answer_eval import score_answer, summarize
    from nyaya.evaluation import Question

    q1 = Question("mul-01", "multi", "q", ("54", "61"), {}, "dev")
    a1 = Answer("q", "x", True, ["54", "99"], ["99"])
    r1 = score_answer(q1, a1)
    assert r1["citation_precision"] == 0.5 and r1["citation_recall"] == 0.5 and r1["any_gold_cited"]
    q2 = Question("una-01", "unanswerable", "q", (), {}, "dev")
    r2 = score_answer(q2, Answer("q", "not in the text", False, [], []))
    assert r2["correct_refusal"] is True
    s = summarize([r1, r2])
    assert s["multi"]["citation_precision"] == 0.5 and s["unanswerable"]["correct_refusal"] == 1.0
    assert s["all"]["unsupported_citation_rate"] == 0.5


def test_judge_parsing_and_faithfulness():
    from nyaya.judge import faithfulness, parse_judgement

    claims = parse_judgement('{"claims": [{"claim": "a", "supported": true}, {"claim": "b", "supported": false}]}')
    assert faithfulness(claims) == 0.5
    assert faithfulness([]) == 1.0
    assert parse_judgement("no json here") is None and faithfulness(None) is None


def test_answer_passes_max_tokens_and_records_finish_reason():
    class C(FakeClient):
        def complete(self, messages, json_mode=False, max_tokens=600):
            self.max_tokens = max_tokens
            return Completion(json.dumps(self.reply), 100, 20, 0.01, "stop")

    client = C({"answerable": False, "answer": "No.", "citations": []})
    a = answer_question("q", FakeRetriever([]), client, max_tokens=1500)
    assert client.max_tokens == 1500 and a.finish_reason == "stop"
