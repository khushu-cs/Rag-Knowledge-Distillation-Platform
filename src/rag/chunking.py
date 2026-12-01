"""Split complaint narratives into search-sized chunks.

Most narratives are short (median about 1,050 characters), so they stay whole.
Long ones are cut at sentence boundaries into ~1,200 character pieces that
overlap by one sentence, so an idea that crosses a cut is still findable.
"""
import re

SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z\[\"'(])")


def split_sentences(text):
    return [s.strip() for s in SENTENCE_END.split(text or "") if s.strip()]


def chunk_text(text, max_chars=1200, overlap_sentences=1):
    """Return a list of chunks; a short text comes back as one chunk."""
    text = (text or "").strip()
    if len(text) <= max_chars:
        return [text] if text else []

    sentences = split_sentences(text)
    chunks, current = [], []
    for sentence in sentences:
        # a single run-on "sentence" longer than the limit is hard-cut
        while len(sentence) > max_chars:
            if current:
                chunks.append(" ".join(current))
                current = []
            chunks.append(sentence[:max_chars])
            sentence = sentence[max_chars:]
        if current and len(" ".join(current + [sentence])) > max_chars:
            chunks.append(" ".join(current))
            current = current[-overlap_sentences:] if overlap_sentences else []
            # never let the carried-over sentence alone exceed the limit
            if len(" ".join(current + [sentence])) > max_chars:
                current = []
        current.append(sentence)
    if current:
        chunks.append(" ".join(current))
    return chunks
