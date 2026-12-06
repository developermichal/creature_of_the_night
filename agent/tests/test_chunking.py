"""Run with:  cd agent && python tests/test_chunking.py   (or pytest)"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.chunking import chunk_pages, normalize_text, split_spans  # noqa: E402


def make_pages(n: int = 6) -> list[str]:
    pages = []
    for p in range(1, n + 1):
        paras = [
            " ".join(f"p{p}w{i}" for i in range(j * 30, j * 30 + 30)) + "."
            for j in range(4)
        ]
        pages.append("\n\n".join(paras))
    return pages


def test_chunk_size_and_progress():
    pages = make_pages()
    chunks = chunk_pages(pages, size=500, overlap=100)
    assert chunks, "no chunks produced"
    assert all(len(c.text) <= 500 for c in chunks)
    assert [c.index for c in chunks] == list(range(len(chunks)))


def test_every_word_is_covered():
    pages = make_pages()
    chunks = chunk_pages(pages, size=500, overlap=100)
    corpus = "\n".join(c.text for c in chunks)
    for page in pages:
        for word in page.replace(".", " ").split():
            assert word in corpus, f"lost {word}"


def test_page_mapping():
    pages = make_pages()
    chunks = chunk_pages(pages, size=500, overlap=100)
    for c in chunks:
        assert 1 <= c.page_start <= c.page_end <= len(pages)
        # the first word of a chunk names the page it starts on
        first = c.text.split()[0]
        if first.startswith("p") and "w" in first:
            assert int(first[1 : first.index("w")]) == c.page_start, (first, c.page_start)
    assert chunks[0].page_start == 1
    assert chunks[-1].page_end == len(pages)


def test_overlap_between_neighbours():
    chunks = chunk_pages(make_pages(), size=500, overlap=100)
    shared = 0
    for a, b in zip(chunks, chunks[1:]):
        if set(a.text.split()[-5:]) & set(b.text.split()[:25]):
            shared += 1
    assert shared >= len(chunks) // 2


def test_empty_and_tiny_pages():
    assert chunk_pages(["", "  ", "\n\n"]) == []
    pages = ["", "x" * 100, "", "y" * 100]
    chunks = chunk_pages(pages, size=1200, overlap=200)
    assert len(chunks) == 1 and chunks[0].page_start == 2 and chunks[0].page_end == 4


def test_always_makes_progress_on_long_tokens():
    spans = split_spans("a" * 5000, size=300, overlap=50)
    assert spans[-1][1] == 5000
    assert all(b[0] > a[0] for a, b in zip(spans, spans[1:]))


def test_bad_arguments():
    for size, overlap in [(0, 0), (100, 100), (100, -1)]:
        try:
            split_spans("text", size, overlap)
        except ValueError:
            continue
        raise AssertionError((size, overlap))


def test_normalize_keeps_indentation():
    code = "def f():\n    return 1   \n\n\n\n    # end"
    assert normalize_text(code) == "def f():\n    return 1\n\n    # end"


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("ok  ", t.__name__)
    print(f"{len(tests)} passed")
