"""Turn retrieved complaints into an answer that cites its sources.

Three ways to write the answer, chosen with --llm (or in the app):

* extractive (default, free, offline): picks the sentences from the retrieved
  complaints that best match the question, and adds counts across the matches
  (which banks, which issues, how often money was refunded). Nothing is
  invented: every sentence is quoted from a complaint and tagged with its ID.
* ollama: a local open model through Ollama (https://ollama.com). Free, runs on
  your laptop, needs `ollama pull llama3.2` once.
* bedrock: a model on AWS Bedrock, using your own AWS credentials from the
  usual AWS environment variables or profile. Model set by BEDROCK_MODEL_ID.

Both LLM options get the same prompt: answer only from the numbered excerpts
and cite complaint IDs in [brackets].
"""
import json
import os
import re
import urllib.request
from dataclasses import dataclass

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

from rag.chunking import split_sentences
from rag.index import analyze

# words that shape a question but say nothing about its topic
QUESTION_WORDS = {"happen", "happens", "why", "how", "what", "customers", "customer",
                  "complain", "complaints", "people", "say", "bank", "banks", "usually"}


def question_terms(text):
    return [w for w in analyze(text) if w not in {analyze(q)[0] for q in QUESTION_WORDS if analyze(q)}]

SYSTEM_PROMPT = (
    "You are an analyst at a retail bank reviewing customer complaints filed with the "
    "CFPB. Answer the question using ONLY the numbered complaint excerpts provided. "
    "After each claim, cite the complaint ID in square brackets, like [18088703]. "
    "If the excerpts do not answer the question, say so. Keep it under 150 words. "
    "These are customers' own accounts and are not verified."
)


@dataclass
class Answer:
    text: str
    method: str
    cited_ids: list


def build_context(hits, max_chars=900):
    blocks = []
    for h in hits.itertuples():
        excerpt = h.text if len(h.text) <= max_chars else h.text[:max_chars] + "..."
        blocks.append(f"[{h.complaint_id}] {h.company} | {h.product} | {h.issue} | "
                      f"{h.date_received:%b %Y}\n{excerpt}")
    return "\n\n".join(blocks)


def build_prompt(question, hits):
    return f"Complaint excerpts:\n\n{build_context(hits)}\n\nQuestion: {question}\nAnswer:"


def summary_line(hits):
    n = len(hits)
    top_company = hits["company"].value_counts()
    top_issue = hits["issue"].value_counts()
    relief = int(hits["monetary_relief"].sum())
    return (f"Across the {n} most relevant complaints: most common issue is "
            f"\"{top_issue.index[0]}\" ({top_issue.iloc[0]} of {n}); "
            f"most named company is {top_company.index[0]} ({top_company.iloc[0]} of {n}); "
            f"{relief} of {n} ended with the company paying money back.")


def extractive_answer(question, hits, n_sentences=4):
    """Pick the best-matching sentences, at most one per complaint."""
    pool = []
    for h in hits.itertuples():
        for s in split_sentences(h.text):
            if 40 <= len(s) <= 400 and s.count("[redacted]") < 3:
                pool.append((h.complaint_id, s))
    if not pool:
        return Answer("No matching complaints were found.", "extractive", [])

    vec = TfidfVectorizer(analyzer=analyze, sublinear_tf=True)
    vec.fit([question] + [s for _, s in pool])
    q_vec = vec.transform([" ".join(question_terms(question)) or question])
    m = vec.transform([s for _, s in pool])
    m = sparse.vstack([q_vec, m]).tocsr()
    sims = (m[1:] @ m[0].T).toarray().ravel()

    chosen, used = [], set()
    for idx in np.argsort(-sims):
        cid, sentence = pool[idx]
        if cid in used or sims[idx] <= 0:
            continue
        chosen.append((cid, sentence))
        used.add(cid)
        if len(chosen) == n_sentences:
            break
    if not chosen:  # question words never appear verbatim; fall back to openings
        chosen = [(h.complaint_id, split_sentences(h.text)[0]) for h in hits.head(n_sentences).itertuples()]

    lines = [summary_line(hits), "", "What customers say:"]
    lines += [f"- \"{s}\" [{cid}]" for cid, s in chosen]
    return Answer("\n".join(lines), "extractive", [cid for cid, _ in chosen])


def _post_json(url, payload, timeout=120):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def ollama_answer(question, hits, model=None, host=None):
    model = model or os.getenv("OLLAMA_MODEL", "llama3.2")
    host = host or os.getenv("OLLAMA_HOST", "http://localhost:11434")
    out = _post_json(f"{host}/api/chat", {
        "model": model, "stream": False, "options": {"temperature": 0.1},
        "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                     {"role": "user", "content": build_prompt(question, hits)}],
    })
    return _finish(out["message"]["content"], f"ollama:{model}", hits)


def bedrock_answer(question, hits, model_id=None, client=None):
    model_id = model_id or os.getenv("BEDROCK_MODEL_ID", "anthropic.claude-3-haiku-20240307-v1:0")
    if client is None:
        import boto3  # optional dependency
        client = boto3.client("bedrock-runtime", region_name=os.getenv("AWS_REGION", "us-east-1"))
    out = client.converse(
        modelId=model_id,
        system=[{"text": SYSTEM_PROMPT}],
        messages=[{"role": "user", "content": [{"text": build_prompt(question, hits)}]}],
        inferenceConfig={"temperature": 0.1, "maxTokens": 400},
    )
    return _finish(out["output"]["message"]["content"][0]["text"], f"bedrock:{model_id}", hits)


def _finish(text, method, hits):
    """Keep only citations that point at complaints we actually retrieved."""
    allowed = set(map(str, hits["complaint_id"]))
    cited = [c for c in dict.fromkeys(re.findall(r"\[(\d{6,9})\]", text)) if c in allowed]
    return Answer(text.strip() + "\n\n" + summary_line(hits), method, [int(c) for c in cited])


def answer(question, hits, llm="extractive", **kwargs):
    if len(hits) == 0:
        return Answer("No complaints matched. Try fewer filters or different words.", llm, [])
    if llm == "ollama":
        return ollama_answer(question, hits, **kwargs)
    if llm == "bedrock":
        return bedrock_answer(question, hits, **kwargs)
    return extractive_answer(question, hits)
