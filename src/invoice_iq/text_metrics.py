import re
from collections import Counter


def normalize(text: str) -> str:
    """Lowercase and drop all whitespace, so 'DE 123 456' == 'de123456'."""
    return re.sub(r"\s+", "", text.lower())


def text_metrics(dataset, results) -> dict:
    """Score values while ignoring location: compare (fieldtype, text) pairs per document."""
    results_by_docid = {r.docid: r for r in results}
    tp = n_extracted = n_gold = 0
    for doc in dataset:
        gold_fields = doc.annotation.fields
        result = results_by_docid.get(doc.docid)
        extracted_fields = result.fields if result else []

        gold = Counter((f.fieldtype, normalize(f.text or "")) for f in gold_fields)
        extracted = Counter((f.fieldtype, normalize(f.text)) for f in extracted_fields)

        tp += sum((gold & extracted).values())   # pairs present in both
        n_extracted += sum(extracted.values())
        n_gold += sum(gold.values())

    precision = tp / n_extracted if n_extracted else 0.0
    recall = tp / n_gold if n_gold else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1,
            "TP": tp, "FP": n_extracted - tp, "FN": n_gold - tp}
