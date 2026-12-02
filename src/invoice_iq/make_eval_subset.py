"""Pick the fixed evaluation subsets once and save their doc ids.

Run once from the repo root, then commit data/splits/:
    python scripts/make_eval_subset.py

val_200.json  -> 200 val docs: every reported result uses exactly these.
train_20.json -> 20 train docs: for trying out prompts (never tune on val_200).
"""

import json
import random
import sys
from pathlib import Path

from docile.dataset import Dataset

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = REPO_ROOT / "data" / "docile"
SPLITS_DIR = REPO_ROOT / "data" / "splits"
SEED = 42


def pick(split: str, n: int) -> list[str]:
    dataset = Dataset(split, DATA_PATH, load_ocr=False)   # skip OCR: we only need ids
    docids = sorted(dataset.docids)                        # sort so file order doesn't matter
    chosen = random.Random(SEED).sample(docids, n)         # same seed -> same docs every time
    return sorted(chosen)


def main(n_val: int = 200, n_train: int = 20) -> None:
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    for split, n in [("val", n_val), ("train", n_train)]:
        out = SPLITS_DIR / f"{split}_{n}.json"
        if out.exists():
            sys.exit(f"{out} already exists. Delete it only if no results depend on it.")
        out.write_text(json.dumps(pick(split, n), indent=1))
        print(f"Wrote {n} {split} doc ids to {out}")


if __name__ == "__main__":
    main()