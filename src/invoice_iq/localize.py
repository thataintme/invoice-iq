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


def find_spans(words, target: str) -> list[tuple[int, int, bool]]:
    """Every run of consecutive words (same page) whose joined text == target.

    Returns (start, end, exact) for each match. exact is False when we only matched after
    ignoring trailing punctuation (e.g. "immediately." vs "immediately").
    """
    strip = ".,:;"
    matches = []
    for start in range(len(words)):
        joined = ""
        for end in range(start, len(words)):
            if words[end][0] != words[start][0]:      # a value never crosses pages
                break
            joined += _norm(words[end][1].text or "")
            if not target.startswith(joined.rstrip(strip)):   # can't match any more: stop early
                break
            if joined == target:
                matches.append((start, end, True))
                break
            if joined.rstrip(strip) == target.rstrip(strip):
                matches.append((start, end, False))
                break
    return matches


def match_score(exact: bool, n_copies: int) -> float:
    """Confidence proxy: how sure are we that this box is the right one?"""
    if not exact:
        return 0.5        # matched only after dropping punctuation
    if n_copies > 1:
        return 0.6        # same text printed several times: may be the wrong copy
    return 1.0            # exact and unique


def localize(result: DocumentResult, doc: Document) -> DocumentResult:
    """Fill page + bbox + score for extracted fields that have no box yet."""
    words = ordered_words(doc)
    used = set()  # (fieldtype, span) already given out, so repeats get the next copy
    for ef in result.fields:
        if ef.bbox is not None:
            continue
        matches = find_spans(words, _norm(ef.text))
        free = [m for m in matches if (ef.fieldtype, m[:2]) not in used]
        if not free:
            continue                                  # not found: stays box-less (scored as a miss)
        start, end, exact = free[0]
        ef.page = words[start][0]
        ef.bbox = _union([w.bbox for _, w in words[start:end + 1]]).to_tuple()
        ef.score = match_score(exact, len(matches))
        used.add((ef.fieldtype, (start, end)))
    return result
