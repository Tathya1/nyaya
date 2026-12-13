import json
import re

from nyaya.corpus import MAX_PASSAGE_CHARS, Article, build_passages, load_articles, normalize_id, split_article
from nyaya.evaluation import load_questions


def test_corpus_loads_with_unique_normalised_ids():
    arts = load_articles()
    ids = [a.id for a in arts]
    assert len(arts) == 465
    assert len(set(ids)) == len(ids)
    assert "239AA" in ids and "239 A A" not in ids
    assert ids[0] == "0" and arts[0].label == "Preamble"
    assert all("\xa0" not in a.text for a in arts)


def test_normalize_id():
    assert normalize_id("239 A A") == "239AA"
    assert normalize_id(21) == "21"
    assert normalize_id("21a") == "21A"


def test_passages_cover_every_article_and_keep_text():
    arts = load_articles()
    passages = build_passages(arts)
    assert {p.article for p in passages} == {a.id for a in arts}
    squash = lambda s: re.sub(r"\s+", "", s)
    for a in arts:
        joined = squash("".join(p.text for p in passages if p.article == a.id))
        assert joined == squash(a.text), a.id  # splitting loses and duplicates nothing


def test_long_articles_split_at_clauses_with_citations():
    passages = [p for p in build_passages(load_articles()) if p.article == "22"]
    assert len(passages) > 1
    assert passages[0].citation.startswith("Article 22(1)")
    assert all(p.citation.startswith("Article 22") for p in passages)


def test_short_article_is_one_passage():
    a = Article("999", "Test", "(1) Short. (2) Also short.")
    (p,) = split_article(a)
    assert p.id == "999" and p.citation == "Article 999"


def test_passages_stay_near_the_size_limit():
    # A passage only exceeds the limit when a single sub-clause or sentence is longer than it.
    longest = max(len(p.text) for p in build_passages(load_articles()))
    assert longest < 1.2 * MAX_PASSAGE_CHARS


def test_question_set_is_well_formed_and_grounded():
    arts = {a.id: a for a in load_articles()}
    qs = load_questions()
    assert len(qs) == 150
    assert len({q.id for q in qs}) == 150
    norm = lambda s: re.sub(r"\s+", " ", s).lower()
    for q in qs:
        assert q.split in ("dev", "test")
        assert set(q.gold) == set(q.evidence)
        assert (q.type == "unanswerable") == (not q.gold)
        for article, quote in q.evidence.items():
            assert article in arts, (q.id, article)
            # every gold citation is backed by a quote that really is in that article
            assert norm(quote) in norm(arts[article].title + " " + arts[article].text), (q.id, article)
