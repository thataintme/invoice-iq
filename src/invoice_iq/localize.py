"""Localization: give each extracted field a page and bbox by finding its text in the OCR words.

The LLM read our ocr_text(), so its values are (mostly) runs of consecutive words in that same
reading order. We rebuild that word sequence and search it.
"""

import re

from docile.dataset import BBox, Document

from schema import DocumentResult


def ordered_words(doc: Document, line_gap: float = 0.008) -> list[tuple[int, object]]:
    """(page, word) pairs in the same reading order ocr_text() uses."""
    out = []
    for page in range(doc.page_count):
        words = sorted(doc.ocr.get_all_words(page, snapped=True), key=lambda w: w.bbox.centroid[1])
        lines, last_y = [], None
        for w in words:
            y = w.bbox.centroid[1]
            if last_y is None or abs(y - last_y) > line_gap:
                lines.append([])
            lines[-1].append(w)
            last_y = y
        for line in lines:
            out.extend((page, w) for w in sorted(line, key=lambda w: w.bbox.left))
    return out


def _norm(text: str) -> str:
    return re.sub(r"\s+", "", text.lower())


def _union(boxes: list[BBox]) -> BBox:
    return BBox(min(b.left for b in boxes), min(b.top for b in boxes),
                max(b.right for b in boxes), max(b.bottom for b in boxes))


def find_span(words, target: str, used: set) -> tuple[int, int] | None:
    """First run of consecutive words (same page, not used yet) whose joined text == target."""
    for start in range(len(words)):
        joined = ""
        for end in range(start, len(words)):
            if words[end][0] != words[start][0]:      # a value never crosses pages
                break
            joined += _norm(words[end][1].text or "")
            if not target.startswith(joined.rstrip(".,:;")):   # can't match any more: stop early
                break
            if joined.rstrip(".,:;") == target.rstrip(".,:;"):  # ignore trailing punctuation
                span = (start, end)
                if span not in used:
                    return span
                break
    return None


def localize(result: DocumentResult, doc: Document) -> DocumentResult:
    """Fill page + bbox (+ score) for extracted fields that have no box yet."""
    words = ordered_words(doc)
    used = set()  # spans already given to a field of the same type, so repeats get the next one
    for ef in result.fields:
        if ef.bbox is not None:
            continue
        span = find_span(words, _norm(ef.text), {s for ft, s in used if ft == ef.fieldtype})
        if span is None:
            continue                                  # not found: stays box-less (scored as a miss)
        start, end = span
        ef.page = words[start][0]
        ef.bbox = _union([w.bbox for _, w in words[start:end + 1]]).to_tuple()
        ef.score = 1.0
        used.add((ef.fieldtype, span))
    return result
