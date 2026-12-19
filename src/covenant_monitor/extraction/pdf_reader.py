"""Read a credit-agreement PDF and segment it into numbered sections.

Credit agreements are long, but covenants live in a handful of sections. Giving
the agent a section index (instead of the whole document) keeps prompts small
and lets every extracted covenant point back to a citable clause.
"""

from __future__ import annotations

import re
from pathlib import Path

from pypdf import PdfReader

from covenant_monitor.models import Agreement, Section

# "Section 6.2 Concentration Limits." / "SECTION 6.2. CONCENTRATION LIMITS"
HEADING_RE = re.compile(
    r"^\s*(?:SECTION|Section)\s+(\d+(?:\.\d+)*)\.?\s+(.{2,120}?)\.?\s*$", re.MULTILINE
)


def extract_pages(pdf_path: str | Path) -> list[str]:
    reader = PdfReader(str(pdf_path))
    return [(page.extract_text() or "") for page in reader.pages]


def _normalise(text: str) -> str:
    text = text.replace("\u00a0", " ").replace("\u2019", "'").replace("\u201c", '"')
    text = text.replace("\u201d", '"').replace("\u2013", "-").replace("\u2014", "-")
    # Drop running headers/footers such as "Page 3", "- 3 -" or "agreement_x - Page 3".
    text = re.sub(r"(?m)^[^\n]{0,60}\bPage \d+( of \d+)?\s*$", "", text)
    text = re.sub(r"(?m)^\s*-?\s*\d{1,3}\s*-?\s*$", "", text)
    # Re-join words hyphenated across line breaks.
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    return text


def segment_sections(pages: list[str]) -> list[Section]:
    """Split page texts into sections keyed by their 'Section X.Y' headings."""
    # Build one string while remembering which page each character came from.
    offsets: list[tuple[int, int]] = []  # (start_char, page_no)
    buf = []
    pos = 0
    for i, page in enumerate(pages, start=1):
        page = _normalise(page)
        offsets.append((pos, i))
        buf.append(page + "\n")
        pos += len(page) + 1
    text = "".join(buf)

    def page_at(char_idx: int) -> int:
        page_no = 1
        for start, p in offsets:
            if start <= char_idx:
                page_no = p
            else:
                break
        return page_no

    matches = list(HEADING_RE.finditer(text))
    sections: list[Section] = []
    if matches and matches[0].start() > 0:
        preamble = text[: matches[0].start()].strip()
        if preamble:
            sections.append(Section(ref="Preamble", title="Preamble", text=preamble, page=1))
    for idx, m in enumerate(matches):
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        body = text[m.end() : end].strip()
        body = re.sub(r"[ \t]*\n[ \t]*", " ", body)  # unwrap lines
        body = re.sub(r"\s{2,}", " ", body)
        sections.append(
            Section(
                ref=f"Section {m.group(1)}",
                title=m.group(2).strip().rstrip("."),
                text=body,
                page=page_at(m.start()),
            )
        )
    if not sections:  # no headings found: treat each page as a section
        sections = [
            Section(ref=f"Page {i}", title=f"Page {i}", text=_normalise(p), page=i)
            for i, p in enumerate(pages, start=1)
        ]
    return sections


def load_agreement(pdf_path: str | Path) -> Agreement:
    pages = extract_pages(pdf_path)
    sections = segment_sections(pages)
    return Agreement(
        name=Path(pdf_path).stem,
        sections=sections,
        full_text="\n\n".join(f"{s.ref} {s.title}. {s.text}" for s in sections),
    )


def agreement_from_text(name: str, text: str) -> Agreement:
    """Build an Agreement from plain text (useful for tests and .txt inputs)."""
    sections = segment_sections([text])
    return Agreement(
        name=name,
        sections=sections,
        full_text="\n\n".join(f"{s.ref} {s.title}. {s.text}" for s in sections),
    )
