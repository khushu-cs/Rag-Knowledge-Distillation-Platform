"""Find the complaints that best match a question.

Search runs over chunks, then results are rolled up to complaints, so one long
complaint can't fill every slot. Filters (product, company, issue, dates) are
applied before ranking, so "Chase, fees, January" searches only those chunks.
"""
from dataclasses import dataclass, field

import joblib
import numpy as np
import pandas as pd

from config import INDEX_DIR
from rag.index import BM25  # noqa: F401  (needed so joblib can load the object)

RRF_K = 60


@dataclass
class Filters:
    products: list = field(default_factory=list)
    companies: list = field(default_factory=list)
    issues: list = field(default_factory=list)
    date_from: str = None
    date_to: str = None


class Retriever:
    def __init__(self, index_dir=INDEX_DIR, encoder=None):
        self.chunks = pd.read_parquet(index_dir / "chunks.parquet")
        self.bm25 = joblib.load(index_dir / "bm25.joblib")
        self.dense = None
        self.encoder = encoder
        faiss_path = index_dir / "dense.faiss"
        if faiss_path.exists():
            try:
                import faiss
                self.dense = faiss.read_index(str(faiss_path))
                if self.encoder is None:
                    from sentence_transformers import SentenceTransformer
                    from rag.index import EMBED_MODEL
                    self.encoder = SentenceTransformer(EMBED_MODEL)
            except ImportError:
                self.dense = None  # embeddings were built elsewhere; keyword search still works

    @property
    def mode(self):
        return "hybrid (BM25 + embeddings)" if self.dense is not None else "keyword (BM25)"

    def _mask(self, f):
        c, m = self.chunks, np.ones(len(self.chunks), dtype=bool)
        if f is None:
            return m
        if f.products:
            m &= c["product"].isin(f.products).to_numpy()
        if f.companies:
            m &= c["company"].isin(f.companies).to_numpy()
        if f.issues:
            m &= c["issue"].isin(f.issues).to_numpy()
        if f.date_from:
            m &= (c["date_received"] >= pd.Timestamp(f.date_from)).to_numpy()
        if f.date_to:
            m &= (c["date_received"] <= pd.Timestamp(f.date_to)).to_numpy()
        return m

    def _bm25_ranking(self, query, mask, depth):
        scores = self.bm25.scores(query)
        scores = np.where(mask, scores, -np.inf)
        top = np.argpartition(-scores, min(depth, len(scores) - 1))[:depth]
        top = top[np.isfinite(scores[top]) & (scores[top] > 0)]
        return top[np.argsort(-scores[top])], scores

    def _dense_ranking(self, query, mask, depth):
        q = self.encoder.encode([query], normalize_embeddings=True).astype("float32")
        # search deep, then drop chunks the filters exclude
        _, ids = self.dense.search(q, min(len(self.chunks), depth * 20))
        ids = [i for i in ids[0] if i >= 0 and mask[i]]
        return np.array(ids[:depth], dtype=int)

    def search(self, query, k=8, filters=None, depth=200):
        """Return the top-k complaints as a DataFrame, best first."""
        mask = self._mask(filters)
        if not mask.any() or not query.strip():
            return self.chunks.head(0).assign(score=[], keyword_score=[])
        bm25_ids, bm25_scores = self._bm25_ranking(query, mask, depth)
        fused = {}
        for rank, i in enumerate(bm25_ids):
            fused[i] = fused.get(i, 0) + 1 / (RRF_K + rank + 1)
        if self.dense is not None:
            for rank, i in enumerate(self._dense_ranking(query, mask, depth)):
                fused[i] = fused.get(i, 0) + 1 / (RRF_K + rank + 1)
        if not fused:
            return self.chunks.head(0).assign(score=[], keyword_score=[])

        ids = np.array(list(fused))
        hits = self.chunks.iloc[ids].copy()
        hits["score"] = [fused[i] for i in ids]
        hits["keyword_score"] = np.maximum(bm25_scores[ids], 0)
        hits = (hits.sort_values("score", ascending=False)
                    .drop_duplicates("complaint_id")  # best chunk per complaint
                    .head(k)
                    .reset_index(drop=True))
        return hits
