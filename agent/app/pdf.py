"""PDF text extraction."""

import logging
from pathlib import Path

log = logging.getLogger(__name__)

_JUNK_TITLE_HINTS = ("microsoft word", "untitled", ".doc", ".indd", ".tex", ".qxd", ".pdf")


def _good_title(title: str) -> bool:
    t = title.strip().lower()
    return len(t) >= 4 and not any(hint in t for hint in _JUNK_TITLE_HINTS)


def extract_pdf(path: Path) -> tuple[str | None, list[str]]:
    """Return (title from PDF metadata or None, text of each page).

    Scanned PDFs without a text layer give empty pages; the caller decides what to do about that.
    """
    from pypdf import PdfReader  # imported lazily so unit tests do not need it

    reader = PdfReader(str(path))
    if reader.is_encrypted:
        try:
            reader.decrypt("")
        except Exception as exc:
            raise ValueError("PDF is password protected") from exc

    title = None
    try:
        meta_title = (reader.metadata.title or "") if reader.metadata else ""
        if _good_title(meta_title):
            title = meta_title.strip()
    except Exception:
        pass

    pages: list[str] = []
    for number, page in enumerate(reader.pages, start=1):
        try:
            pages.append(page.extract_text() or "")
        except Exception as exc:  # one broken page should not kill a whole book
            log.warning("%s: page %d could not be read (%s)", path.name, number, exc)
            pages.append("")
    return title, pages
