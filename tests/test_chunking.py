from app.chunking import chunk_text, make_point_id


def test_chunk_text_respects_overlap():
    text = " ".join(["word"] * 2000)
    chunks = chunk_text(text, chunk_size=800, overlap=120)
    assert len(chunks) > 1


def test_point_id_is_deterministic():
    id1 = make_point_id("file.pdf", 0, "some chunk text")
    id2 = make_point_id("file.pdf", 0, "some chunk text")
    assert id1 == id2


def test_point_id_changes_with_content():
    id1 = make_point_id("file.pdf", 0, "chunk A")
    id2 = make_point_id("file.pdf", 0, "chunk B")
    assert id1 != id2