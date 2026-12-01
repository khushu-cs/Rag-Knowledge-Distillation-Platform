"""Measure how good the search is, with numbers instead of eyeballing.

There is no hand-labelled answer key for "which complaints answer this
question", so this uses one the CFPB already provides: every complaint has a
sub-issue picked by the customer (e.g. "Charged too much interest").

For each of the 45+ sub-issues with at least 150 narratives:
  1. the sub-issue text becomes the search question,
  2. search runs within that product (as a user would filter),
  3. a result counts as relevant if its complaint has that sub-issue.

Reported per method:
  precision@10  share of the top 10 results that are relevant
  hit@3         was at least one of the top 3 relevant
  MRR           1 / position of the first relevant result, averaged
  lift          precision@10 divided by the share you'd get picking at random

Methods compared: plain TF-IDF, BM25 without stemming, BM25 with stemming (the
one the app uses), and embeddings/hybrid if they were built.
"""
import json
import time

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from config import INDEX_DIR, REPORTS_DIR
from rag.index import BM25
from rag.retriever import Filters, Retriever

MIN_NARRATIVES = 150
SKIP = {"Other problem"}  # too vague to be a question


class PlainBM25(BM25):
    """Same scoring, but words are only lower-cased (no stemming)."""

    def __init__(self):
        super().__init__()
        self.vectorizer = CountVectorizer(stop_words="english", min_df=2, dtype=np.float32,
                                          token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z0-9']+\b")


class TfidfSearch:
    def fit(self, texts):
        self.vec = TfidfVectorizer(stop_words="english", min_df=2, sublinear_tf=True)
        self.matrix = self.vec.fit_transform(texts).tocsr()
        return self

    def scores(self, query):
        return (self.matrix @ self.vec.transform([query]).T).toarray().ravel()


def build_queries(chunks):
    per_complaint = chunks.drop_duplicates("complaint_id")
    counts = (per_complaint.dropna(subset=["sub_issue"])
              .groupby(["product", "sub_issue"]).size().reset_index(name="n"))
    product_size = per_complaint.groupby("product").size()
    counts = counts[(counts.n >= MIN_NARRATIVES) & ~counts.sub_issue.isin(SKIP)].copy()
    counts["base_rate"] = counts.n / counts["product"].map(product_size)
    return counts.reset_index(drop=True)


def rank_complaints(scores, chunks, mask, k):
    scores = np.where(mask, scores, -np.inf)
    order = np.argsort(-scores)[: k * 20]
    order = order[np.isfinite(scores[order])]
    return chunks.iloc[order].drop_duplicates("complaint_id").head(k)


def score_run(ranked_lists, queries, k=10):
    rows = []
    for q, ranked in zip(queries.itertuples(), ranked_lists):
        rel = (ranked["sub_issue"] == q.sub_issue).to_numpy()
        first = np.argmax(rel) + 1 if rel.any() else None
        rows.append({"product": q.product, "sub_issue": q.sub_issue,
                     "precision_at_10": rel[:k].mean() if len(rel) else 0.0,
                     "hit_at_3": float(rel[:3].any()),
                     "rr": 1 / first if first else 0.0,
                     "base_rate": q.base_rate})
    df = pd.DataFrame(rows)
    df["lift"] = df.precision_at_10 / df.base_rate
    return df


def main(k=10):
    retriever = Retriever()
    chunks = retriever.chunks
    queries = build_queries(chunks)
    texts = chunks["text"].tolist()

    t0 = time.time()
    baselines = {
        "TF-IDF (no stemming)": TfidfSearch().fit(texts),
        "BM25 (no stemming)": PlainBM25().fit(texts),
    }
    print(f"eval    baselines built in {time.time() - t0:.0f}s; {len(queries)} questions")

    results, per_query = [], []
    methods = list(baselines) + ["BM25 + stemming (app)"]
    if retriever.dense is not None:
        methods.append("Hybrid BM25 + embeddings (app)")

    for method in methods:
        ranked, t = [], time.time()
        for q in queries.itertuples():
            if method in baselines:
                mask = (chunks["product"] == q.product).to_numpy()
                ranked.append(rank_complaints(baselines[method].scores(q.sub_issue), chunks, mask, k))
            elif method.startswith("BM25 + stemming"):
                mask = (chunks["product"] == q.product).to_numpy()
                ranked.append(rank_complaints(retriever.bm25.scores(q.sub_issue), chunks, mask, k))
            else:
                ranked.append(retriever.search(q.sub_issue, k=k, filters=Filters(products=[q.product])))
        ms = (time.time() - t) / len(queries) * 1000
        df = score_run(ranked, queries, k)
        df["method"] = method
        per_query.append(df)
        results.append({"method": method,
                        "precision_at_10": round(df.precision_at_10.mean(), 3),
                        "hit_at_3": round(df.hit_at_3.mean(), 3),
                        "mrr": round(df.rr.mean(), 3),
                        "random_precision": round(df.base_rate.mean(), 3),
                        "lift_vs_random": round(df.precision_at_10.mean() / df.base_rate.mean(), 1),
                        "ms_per_query": round(ms, 1)})
        print(f"eval    {method:<32} P@10 {results[-1]['precision_at_10']:.3f}  "
              f"hit@3 {results[-1]['hit_at_3']:.3f}  MRR {results[-1]['mrr']:.3f}  {ms:.0f} ms")

    pd.DataFrame(results).to_csv(REPORTS_DIR / "retrieval_eval.csv", index=False)
    pd.concat(per_query).to_csv(REPORTS_DIR / "retrieval_eval_by_question.csv", index=False)
    info = json.loads((INDEX_DIR / "index_info.json").read_text())
    info["eval_questions"] = int(len(queries))
    (REPORTS_DIR / "retrieval_eval_info.json").write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    from rag import evaluate as _e
    _e.main()
