"""⑤b Optional reranking: re-score the best candidate chunks with a cross-encoder.

Retrieval (BM25 / dense / hybrid) looks at the query and each chunk separately.
A cross-encoder reads the query and one chunk TOGETHER and outputs one relevance score,
which is slower but usually better at telling similar sections apart.
We only rerank the top few candidates (rerank_n), because every candidate costs one model call.

  * LexicalReranker - word-overlap score, offline, for tests only.
  * STReranker      - a real cross-encoder (default BAAI/bge-reranker-v2-m3, multilingual).
                      Scores are raw logits: only their ORDER is used, not their size.
"""
from tokenize_zh_de import tokenize


class LexicalReranker:
    """Counts distinct query words that appear in the chunk. Not a real reranker."""

    name = "lexical"

    def score(self, query: str, texts: list[str]) -> list[float]:
        q = set(tokenize(query))
        return [float(len(q & set(tokenize(t)))) for t in texts]


class STReranker:
    """sentence-transformers CrossEncoder. The model is downloaded on first use."""

    def __init__(self, model_name: str = "BAAI/bge-reranker-v2-m3", batch_size: int = 16,
                 max_length: int = 512):
        from sentence_transformers import CrossEncoder  # lazy: heavy import

        self.name = model_name
        self.batch_size = batch_size
        self.model = CrossEncoder(model_name, max_length=max_length)

    def score(self, query: str, texts: list[str]) -> list[float]:
        pairs = [(query, t) for t in texts]
        scores = self.model.predict(pairs, batch_size=self.batch_size, show_progress_bar=False)
        return [float(s) for s in scores]


def make_reranker(name: str):
    if name in (None, "", "none"):
        return None
    if name == "lexical":
        return LexicalReranker()
    return STReranker(name)
