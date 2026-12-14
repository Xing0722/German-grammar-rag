from chunking import build_chunks
from index import HashEmbedder, build_index, load_jsonl
from pathlib import Path
from rerank import LexicalReranker, make_reranker
from retrieve import retrieve

ROOT = Path(__file__).resolve().parent.parent
SECTIONS = load_jsonl(ROOT / "data/demo/sections.jsonl")


def fresh_index():
    return build_index(build_chunks(SECTIONS, 500, 80), HashEmbedder())


class ReverseReranker:
    """Gives the LOWEST score to the chunk the retriever liked best."""
    def score(self, query, texts):
        return [float(i) for i in range(len(texts))]


def test_make_reranker_options():
    assert make_reranker("none") is None
    assert make_reranker("") is None
    assert isinstance(make_reranker("lexical"), LexicalReranker)


def test_lexical_reranker_prefers_chunk_with_query_words():
    s = LexicalReranker().score("mit 与格", ["完全无关的句子", "mit 后面接与格"])
    assert s[1] > s[0]


def test_no_reranker_leaves_ranking_unchanged():
    idx = fresh_index()
    a = retrieve(idx, "介词 与格", "hybrid")
    idx.reranker = None
    assert a == retrieve(idx, "介词 与格", "hybrid")


def test_reranker_can_change_order_but_not_the_candidate_set():
    idx = fresh_index()
    base = retrieve(idx, "介词 与格 宾格", "hybrid", top_sections=6)
    idx.reranker, idx.rerank_n = ReverseReranker(), 30
    rer = retrieve(idx, "介词 与格 宾格", "hybrid", top_sections=6)
    assert [r["section_id"] for r in rer] != [r["section_id"] for r in base]
    assert set(r["section_id"] for r in rer) == set(r["section_id"] for r in base)
    assert [r["rank"] for r in rer] == list(range(1, len(rer) + 1))


def test_chunks_beyond_rerank_n_stay_behind_reranked_ones():
    idx = fresh_index()
    idx.reranker, idx.rerank_n = ReverseReranker(), 1      # one chunk: order cannot change
    base = build_index(build_chunks(SECTIONS, 500, 80), HashEmbedder())
    assert [r["section_id"] for r in retrieve(idx, "与格", "hybrid")] == \
           [r["section_id"] for r in retrieve(base, "与格", "hybrid")]


def test_run_e4_end_to_end_on_demo_corpus(tmp_path, monkeypatch):
    import sys
    import run_e4
    argv = ["run_e4.py", "--sections", str(ROOT / "data/demo/sections.jsonl"),
            "--questions", str(ROOT / "data/eval/demo_questions.jsonl"),
            "--model", "hash", "--rerank", "lexical", "--sizes", "200", "500",
            "--index-dir", str(tmp_path / "idx"), "--results-dir", str(tmp_path / "res")]
    monkeypatch.setattr(sys, "argv", argv)
    run_e4.main()
    assert (tmp_path / "res" / "e4_summary.md").exists()
    assert (tmp_path / "res" / "e4_rerank-500.json").exists()
    text = (tmp_path / "res" / "e4_summary.md").read_text(encoding="utf-8")
    assert "baseline" in text and "size-200" in text and "rerank-500" in text
