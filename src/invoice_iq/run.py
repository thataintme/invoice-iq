

import argparse

from docile.dataset import Dataset
from extractors import get_extractor, list_extractors
from text_metrics import text_metrics
import json
from evaluate import evaluate
from pathlib import Path

import shutil


REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = REPO_ROOT / "data" / "docile"
SPLITS_DIR = REPO_ROOT / "data" / "splits"

OUTPUTS_DIR = REPO_ROOT / "outputs"
CACHE_LOCATION = REPO_ROOT / "outputs" / "cache"


def main(args):
    if args.clear_cache:
        shutil.rmtree(CACHE_LOCATION)

    ids = json.loads((SPLITS_DIR / f"{args.split}.json").read_text())
    ds = Dataset(args.split, DATA_PATH, docids=ids)
    extractor = get_extractor(args.extractor, model=args.model)
    results = extractor.extract_all(ds)

    eval_results = evaluate(ds, results)
    n_fields = sum(len(r.fields) for r in results)
    n_localized = sum(f.bbox is not None for r in results for f in r.fields)


    metrics = {
        "kile": eval_results.get_metrics("kile") if eval_results else None,
        # "kile_note": None if eval_results else "evaluator skipped: no field had a bbox",
        "n_fields": n_fields,
        "n_localized": n_localized,
        "text": text_metrics(ds, results),
        "n_docs": len(results),
        "n_errors": sum(r.error is not None for r in results),
        "mean_latency_s": sum(r.latency_s or 0 for r in results) / len(results),
        "total_cost_usd": sum(r.cost_usd or 0 for r in results),
    }

    out_dir = REPO_ROOT / "outputs" / "runs" / f"{args.extractor}_{args.model}_{args.split}"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "predictions.jsonl", "w") as f:
        for r in results:
            f.write(json.dumps(r.to_dict()) + "\n")
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description = 'Entry point for Invoice-IQ')
    parser.add_argument('--extractor', help=f'name of the extractor - one of [{list_extractors()}]')
    parser.add_argument('--model', help='model name - available models: [gemini-3.5-flash-lite]')
    parser.add_argument('--split', help='which split to use (from data/splits), one of [train_20, val_200]')
    parser.add_argument('--clear_cache', help='use this option to delete cache and start over', action=argparse.BooleanOptionalAction)
    args = parser.parse_args()

    main(args)
