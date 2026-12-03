from docile.dataset import Document


def ocr_text(doc: Document, line_gap: float = 0.008) -> str:
    """OCR words of every page as plain text in reading order (top to bottom, left to right)."""
    out = []
    for page in range(doc.page_count):
        words = doc.ocr.get_all_words(page, snapped=True)
        words = sorted(words, key=lambda w: w.bbox.centroid[1])   # 1. top to bottom only

        lines = []
        last_y = None
        for w in words:
            y = w.bbox.centroid[1]
            if last_y is None or abs(y - last_y) > line_gap:        # 2. moved down -> new line
                lines.append([])
            lines[-1].append(w)                                     #    keep the word object
            last_y = y

        if doc.page_count > 1:
            out.append(f"--- page {page} ---")
        for line in lines:                                          # 3. left to right within a line
            out.append(" ".join(w.text for w in sorted(line, key=lambda w: w.bbox.left)))
    return "\n".join(out)

# Debug
from docile.dataset import Document, Dataset
from pathlib import Path
import json
REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = REPO_ROOT / "data" / "docile"
SPLIT = "val_200"
ids = json.loads((REPO_ROOT / "data" / "splits" / f"{SPLIT}.json").read_text())
ds = Dataset(SPLIT, DATA_PATH, docids=ids, load_ocr=False)
ocr_text(ds[2])
