from collections import Counter, defaultdict
from text_metrics import normalize


def show_errors(ds, results, top_types=8, per_type=4):
    """Print the field types with the most errors, with example values and their docids."""
    missed, wrong = Counter(), Counter()
    examples = defaultdict(list)
    by_id = {r.docid: r for r in results}
    for doc in ds:
        gold = Counter((f.fieldtype, normalize(f.text or "")) for f in doc.annotation.fields)
        ext = Counter((f.fieldtype, normalize(f.text)) for f in by_id[doc.docid].fields)
        for (ft, t), n in (gold - ext).items():
            missed[ft] += n
            examples[ft].append(("MISSED", t, doc.docid))
        for (ft, t), n in (ext - gold).items():
            wrong[ft] += n
            examples[ft].append(("EXTRA ", t, doc.docid))

    for ft, n in (missed + wrong).most_common(top_types):
        print(f"\n{ft}: missed {missed[ft]}, extra {wrong[ft]}")
        for kind, t, docid in examples[ft][:per_type]:
            print(f"    {kind} [{docid}] {t[:60]}")


