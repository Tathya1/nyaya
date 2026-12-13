from nyaya.bm25 import BM25, tokenize
from nyaya.evaluation import RetrievalScores, dedupe_articles


def test_tokenizer_keeps_article_numbers_and_drops_glue_words():
    assert tokenize("Article 21A of the Constitution") == ["article", "21a", "constitution"]
    assert "not" in tokenize("shall not")  # negation matters in legal text


def test_bm25_ranks_the_matching_document_first():
    docs = ["the president is elected", "the governor appoints the chief minister", "elections are conducted"]
    bm = BM25(docs)
    assert bm.search("who appoints the chief minister", 1)[0][0] == 1
    assert bm.search("nothing matches here xyz", 3) == []


def test_rare_terms_weigh_more():
    docs = ["common common rare", "common common common"]
    bm = BM25(docs)
    assert bm.scores("rare")[0] > 0 and 1 not in bm.scores("rare")


def test_metrics():
    s = RetrievalScores()
    s.add(["1", "2", "3"], ["2"], [1, 3])
    s.add(["4", "5", "6"], ["5", "9"], [1, 3])
    out = s.summary()
    assert out["hit@1"] == 0.0 and out["hit@3"] == 1.0
    assert out["recall@3"] == 0.75  # (1 + 0.5) / 2
    assert out["mrr"] == 0.5  # (1/2 + 1/2) / 2
    assert dedupe_articles(["1", "1", "2", "1"]) == ["1", "2"]


def test_stemming_matches_word_forms():
    from nyaya.bm25 import tokenize as tok
    assert tok("pardons", stem=True) == tok("pardon", stem=True)
    assert tok("Article 21A", stem=True) == ["articl", "21a"]


def test_referenced_articles():
    from nyaya.retrievers import referenced_articles
    assert referenced_articles("What does Article 21A say?") == ["21A"]
    assert referenced_articles("Compare articles 54, 55 and 61") == ["54", "55", "61"]
    assert referenced_articles("art. 243ZT and Art 14") == ["243ZT", "14"]
    assert referenced_articles("How is the President elected?") == []


def test_search_puts_referenced_article_passages_first():
    from nyaya.corpus import build_passages, load_articles
    from nyaya.retrievers import BM25Retriever
    r = BM25Retriever(build_passages(load_articles()), stem=True, follow_refs=True)
    hits = r.search("What does Article 22 say about arrest?", 5)
    assert [p.article for p, _ in hits[:3]] == ["22", "22", "22"]  # article 22 has three passages
    assert r.rank_articles("What does Article 22 say about arrest?", 3)[0] == "22"
