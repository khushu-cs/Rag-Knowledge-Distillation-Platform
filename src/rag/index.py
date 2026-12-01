"""Build and load the search index over complaint narratives.

Two kinds of search, both stored in data/index/:

* Keyword search (BM25), always built. BM25 is the scoring method behind
  most search engines: a chunk scores higher when it contains the question's
  rarer words, and long chunks are not rewarded just for being long. It needs
  no model download, so it works on any laptop.
* Meaning search (embeddings + FAISS), optional. A small sentence-transformer
  turns each chunk into a vector so "card was stolen" can match "someone used
  my card without permission". Built only with --dense, because it downloads
  the model from Hugging Face the first time.

When both exist, results are merged with reciprocal rank fusion (RRF): each
chunk gets 1/(60 + rank) from each list and the totals are sorted.
"""
import argparse
import json
import re
import time
from functools import lru_cache

import duckdb
import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer

from config import INDEX_DIR, SILVER_DIR
from rag.chunking import chunk_text

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
META_COLS = ["complaint_id", "date_received", "product", "issue", "sub_issue",
             "company", "state", "company_response", "monetary_relief"]


def load_corpus(silver_path=None):
    """One row per unique narrative; exact duplicates are indexed once."""
    path = silver_path or SILVER_DIR / "complaints.parquet"
    con = duckdb.connect()
    return con.execute(f"""
        SELECT {", ".join(META_COLS)}, narrative
        FROM read_parquet('{path}')
        WHERE has_narrative AND narrative_chars >= 50
        QUALIFY row_number() OVER (PARTITION BY narrative ORDER BY complaint_id) = 1
        ORDER BY complaint_id
    """).df()


def make_chunks(corpus, max_chars=1200):
    rows = []
    for rec in corpus.itertuples(index=False):
        for i, text in enumerate(chunk_text(rec.narrative, max_chars=max_chars)):
            row = {c: getattr(rec, c) for c in META_COLS}
            row.update(chunk_no=i, text=text)
            rows.append(row)
    chunks = pd.DataFrame(rows)
    chunks["date_received"] = pd.to_datetime(chunks["date_received"])
    return chunks


_STEMMER = PorterStemmer()
_TOKEN = re.compile(r"[a-z][a-z0-9']+")


@lru_cache(maxsize=200_000)
def _stem(word):
    return _STEMMER.stem(word)


def analyze(text):
    """Lower-case, drop stop words and privacy masks, reduce words to their stem
    (charges/charged/charging -> charg) so different forms of a word match."""
    words = _TOKEN.findall(text.lower())
    return [_stem(w) for w in words if w not in ENGLISH_STOP_WORDS and w != "redacted"]


class BM25:
    """BM25 stored as one sparse matrix: rows are chunks, columns are words."""

    def __init__(self, k1=1.5, b=0.75, min_df=2):
        self.k1, self.b = k1, b
        self.vectorizer = CountVectorizer(analyzer=analyze, min_df=min_df, dtype=np.float32)

    def fit(self, texts):
        tf = self.vectorizer.fit_transform(texts).tocsr()
        n_docs = tf.shape[0]
        df = np.bincount(tf.indices, minlength=tf.shape[1])
        self.idf = np.log(1 + (n_docs - df + 0.5) / (df + 0.5)).astype(np.float32)
        doc_len = np.asarray(tf.sum(axis=1)).ravel()
        norm = self.k1 * (1 - self.b + self.b * doc_len / doc_len.mean())
        tf = tf.tocoo()
        weight = tf.data * (self.k1 + 1) / (tf.data + norm[tf.row]) * self.idf[tf.col]
        self.matrix = sparse.csc_matrix((weight, (tf.row, tf.col)), shape=tf.shape)
        return self

    def scores(self, query):
        terms = self.vectorizer.transform([query]).indices
        if len(terms) == 0:
            return np.zeros(self.matrix.shape[0], dtype=np.float32)
        return np.asarray(self.matrix[:, terms].sum(axis=1)).ravel()


def build_dense(texts, batch_size=128):
    from sentence_transformers import SentenceTransformer  # optional dependency
    import faiss

    model = SentenceTransformer(EMBED_MODEL)
    vectors = model.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                           show_progress_bar=True).astype("float32")
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    faiss.write_index(index, str(INDEX_DIR / "dense.faiss"))
    return vectors.shape


def build(dense=False, silver_path=None):
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    corpus = load_corpus(silver_path)
    chunks = make_chunks(corpus)
    bm25 = BM25().fit(chunks["text"].tolist())
    # zstd level 19 keeps the file under GitHub's 25 MB web-upload limit
    chunks.to_parquet(INDEX_DIR / "chunks.parquet", index=False, compression="zstd", compression_level=19)
    joblib.dump(bm25, INDEX_DIR / "bm25.joblib", compress=3)
    info = {
        "narratives_indexed": int(len(corpus)),
        "chunks": int(len(chunks)),
        "vocabulary": int(len(bm25.vectorizer.vocabulary_)),
        "dense": False,
        "seconds_bm25": round(time.time() - t0, 1),
    }
    if dense:
        t1 = time.time()
        shape = build_dense(chunks["text"].tolist())
        info.update(dense=True, embed_model=EMBED_MODEL, embed_dim=int(shape[1]),
                    seconds_dense=round(time.time() - t1, 1))
    (INDEX_DIR / "index_info.json").write_text(json.dumps(info, indent=2))
    print(f"index   {info['narratives_indexed']:,} narratives -> {info['chunks']:,} chunks, "
          f"{info['vocabulary']:,} words" + (" + embeddings" if dense else ""))
    return info


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dense", action="store_true", help="also build embeddings (downloads a model)")
    # import through the package so the saved BM25 object is "rag.index.BM25",
    # not "__main__.BM25", and loads cleanly from the app later
    from rag import index as _index
    _index.build(dense=ap.parse_args().dense)
