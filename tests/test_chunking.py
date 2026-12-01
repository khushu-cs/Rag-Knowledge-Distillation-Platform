from rag.chunking import chunk_text, split_sentences


def test_short_text_is_one_chunk():
    assert chunk_text("My card was charged twice.") == ["My card was charged twice."]


def test_empty_text_gives_no_chunks():
    assert chunk_text("") == [] and chunk_text(None) == []


def test_long_text_respects_limit_and_overlaps():
    text = " ".join(f"Sentence number {i} is about a disputed charge." for i in range(80))
    chunks = chunk_text(text, max_chars=300)
    assert len(chunks) > 1
    assert all(len(c) <= 300 for c in chunks)
    # one sentence carried over between neighbouring chunks
    assert chunks[0].split(". ")[-1].rstrip(".") in chunks[1]


def test_run_on_sentence_is_hard_cut():
    chunks = chunk_text("a" * 2500, max_chars=1000)
    assert [len(c) for c in chunks] == [1000, 1000, 500]


def test_sentence_split_keeps_redaction_tags():
    assert split_sentences("I called. [redacted] said no.") == ["I called.", "[redacted] said no."]
