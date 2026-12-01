import joblib
import pandas as pd
import pytest

from rag.answer import _finish, answer
from rag.index import BM25, analyze
from rag.retriever import Filters, Retriever

DOCS = [
    (1, "Credit card", "Fees or interest", "BANK A", "I was charged interest after paying my balance in full."),
    (2, "Credit card", "Fees or interest", "BANK B", "A late fee was charged even though my payment was on time."),
    (3, "Checking or savings account", "Managing an account", "BANK A", "The bank keeps freezing my checking account and held my funds."),
    (4, "Checking or savings account", "Closing an account", "BANK C", "They closed my savings account without notice."),
    (5, "Credit card", "Problem with a purchase shown on your statement", "BANK B", "My fraud dispute for an unauthorized charge was denied."),
]


@pytest.fixture
def index_dir(tmp_path):
    chunks = pd.DataFrame([{
        "complaint_id": 10_000_000 + cid, "date_received": pd.Timestamp("2025-10-01") + pd.Timedelta(days=cid),
        "product": prod, "issue": issue, "sub_issue": None, "company": co, "state": "NJ",
        "company_response": "Closed with explanation", "monetary_relief": cid == 1,
        "chunk_no": 0, "text": text} for cid, prod, issue, co, text in DOCS])
    chunks.to_parquet(tmp_path / "chunks.parquet")
    joblib.dump(BM25(min_df=1).fit(chunks.text.tolist()), tmp_path / "bm25.joblib")
    return tmp_path


def test_analyze_stems_and_drops_masks():
    assert analyze("Charges charged [redacted] the") == ["charg", "charg"]


def test_bm25_ranks_the_matching_complaint_first(index_dir):
    hits = Retriever(index_dir).search("charged interest after paying in full", k=3)
    assert hits.iloc[0].complaint_id == 10_000_001


def test_stemming_matches_other_word_forms(index_dir):
    hits = Retriever(index_dir).search("freezes", k=1)
    assert hits.iloc[0].complaint_id == 10_000_003


def test_filters_are_applied_before_ranking(index_dir):
    r = Retriever(index_dir)
    hits = r.search("account", k=5, filters=Filters(companies=["BANK C"]))
    assert set(hits.company) == {"BANK C"}
    hits = r.search("charged", k=5, filters=Filters(date_to="2025-10-02"))
    assert set(hits.complaint_id) <= {10_000_001}


def test_no_match_returns_empty(index_dir):
    assert Retriever(index_dir).search("zebra", k=3).empty


def test_extractive_answer_quotes_and_cites(index_dir):
    hits = Retriever(index_dir).search("late fee charged", k=3)
    a = answer("Why was a late fee charged?", hits)
    assert a.method == "extractive"
    assert 10_000_002 in a.cited_ids
    assert "[10000002]" in a.text


def test_llm_citations_outside_results_are_dropped(index_dir):
    hits = Retriever(index_dir).search("fraud dispute denied", k=2)
    a = _finish("Disputes were denied [10000005] and also [99999999].", "test", hits)
    assert a.cited_ids == [10_000_005]


def test_bedrock_path_uses_converse(index_dir):
    class FakeClient:
        def converse(self, **kw):
            assert "Complaint excerpts" in kw["messages"][0]["content"][0]["text"]
            return {"output": {"message": {"content": [{"text": "Fees were charged [10000002]."}]}}}

    hits = Retriever(index_dir).search("late fee", k=2)
    a = answer("Why fees?", hits, llm="bedrock", client=FakeClient(), model_id="test-model")
    assert a.method == "bedrock:test-model" and a.cited_ids == [10_000_002]


def test_ollama_path_posts_chat_request(index_dir, monkeypatch):
    import rag.answer as ans
    seen = {}

    def fake_post(url, payload, timeout=120):
        seen.update(url=url, payload=payload)
        return {"message": {"content": "Accounts were frozen [10000003]."}}

    monkeypatch.setattr(ans, "_post_json", fake_post)
    hits = Retriever(index_dir).search("freezing account", k=2)
    a = answer("Why frozen?", hits, llm="ollama", model="llama3.2", host="http://x:1")
    assert seen["url"] == "http://x:1/api/chat"
    assert seen["payload"]["messages"][0]["role"] == "system"
    assert a.cited_ids == [10_000_003]
