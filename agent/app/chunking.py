"""Pure-Python text chunking with page tracking (no third-party imports, easy to test)."""

import re
from bisect import bisect_right
from dataclasses import dataclass

_SEPARATORS = ("\n\n", "\n", ". ", " ")


@dataclass(frozen=True)
class Chunk:
    index: int
    text: str
    page_start: int  # 1-based
    page_end: int  # 1-based


def normalize_text(text: str) -> str:
    """Light cleanup that keeps code indentation intact."""
    text = text.replace("\x00", "")
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_spans(text: str, size: int, overlap: int) -> list[tuple[int, int]]:
    """Split `text` into (start, end) spans of at most `size` characters.

    Cuts prefer paragraph, line, sentence, then word boundaries in the last 40% of a window.
    Consecutive spans overlap by roughly `overlap` characters, starting on a word boundary.
    """
    if size <= 0:
        raise ValueError("size must be positive")
    if not 0 <= overlap < size:
        raise ValueError("overlap must be in [0, size)")

    n = len(text)
    spans: list[tuple[int, int]] = []
    start = 0
    while start < n:
        end = min(start + size, n)
        if end < n:
            lo = start + int(size * 0.6)
            for sep in _SEPARATORS:
                idx = text.rfind(sep, lo, end)
                if idx != -1:
                    end = idx + len(sep)
                    break
        spans.append((start, end))
        if end >= n:
            break
        nxt = max(end - overlap, start + 1)
        while nxt < end and not text[nxt - 1].isspace():  # do not begin in the middle of a word
            nxt += 1
        start = nxt
    return spans


def chunk_pages(pages: list[str], size: int = 1200, overlap: int = 200, min_chars: int = 40) -> list[Chunk]:
    """Chunk a whole book. Chunks may cross page boundaries; each keeps its first and last page."""
    parts: list[str] = []
    starts: list[int] = []
    pos = 0
    for raw in pages:
        text = normalize_text(raw)
        starts.append(pos)
        parts.append(text)
        pos += len(text) + 2  # pages are joined with a blank line
    full = "\n\n".join(parts)

    def page_of(offset: int) -> int:
        return bisect_right(starts, offset)  # bisect_right(...) - 1 is the index, +1 makes it 1-based

    chunks: list[Chunk] = []
    for start, end in split_spans(full, size, overlap):
        raw = full[start:end]
        text = raw.strip()
        if len(text) < min_chars:
            continue
        first = start + (len(raw) - len(raw.lstrip()))
        last = start + len(raw.rstrip()) - 1
        chunks.append(Chunk(len(chunks), text, page_of(first), page_of(last)))
    return chunks
