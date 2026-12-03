"""Describe the val_200 evaluation subset and write docs/val_200_stats.md.

    python scripts/explore.py
"""

import json
from collections import Counter
from pathlib import Path

from docile.dataset import Dataset
from tabulate import tabulate  # installed with docile-benchmark

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = REPO_ROOT / "data" / "docile"
SPLIT = "val_200"


def main() -> None:
    ids = json.loads((REPO_ROOT / "data" / "splits" / f"{SPLIT}.json").read_text())
    ds = Dataset(SPLIT, DATA_PATH, docids=ids, load_ocr=False)
    train = Dataset("train", DATA_PATH, load_ocr=False)
    train_clusters = Counter(doc.annotation.cluster_id for doc in train)

    pages = Counter(doc.page_count for doc in ds)
    doc_types = Counter(doc.annotation.document_type for doc in ds)
    field_counts = Counter(f.fieldtype for doc in ds for f in doc.annotation.fields)
    docs_with = Counter(ft for doc in ds for ft in {f.fieldtype for f in doc.annotation.fields})
    with_line_items = sum(1 for doc in ds if doc.annotation.li_fields)
    unseen_layout = sum(1 for doc in ds if train_clusters[doc.annotation.cluster_id] == 0)

    lines = [
        f"# {SPLIT}: {len(ds)} docs, {ds.total_page_count()} pages",
        "",
        "## Pages per document",
        *[f"- {n} page(s): {c} docs" for n, c in sorted(pages.items())],
        "",
        "## Document types",
        *[f"- {t}: {c}" for t, c in doc_types.most_common()],
        "",
        f"- Docs with line items: {with_line_items}",
        f"- Docs whose layout never appears in train: {unseen_layout}",
        f"- Gold fields in total: {sum(field_counts.values())}",
        "",
        "## Field types (most common first)",
        "",
        tabulate(
            [(ft, docs_with[ft], n) for ft, n in field_counts.most_common()],
            headers=["field type", "docs containing it", "total fields"],
            tablefmt="github",  # aligned columns that are still a valid Markdown table
        ),
    ]
    out = REPO_ROOT / "docs" / f"{SPLIT}_stats.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
