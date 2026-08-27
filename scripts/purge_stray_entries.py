"""Removes index entries that got in through image upload searches.

An older version of POST /api/search/image added every uploaded image to the
index, so the corpus grew whenever somebody searched and the Recall@K numbers
stopped being comparable. COCO ids are 12 digits and upload ids are uuid hex, so
anything that is not 12 digits is a leftover.

Only the index entries are deleted, the files on disk are left alone.

    python scripts/purge_stray_entries.py           # just report
    python scripts/purge_stray_entries.py --apply   # really delete
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

import chromadb
from config import settings


def is_coco_id(image_id: str) -> bool:
    return len(image_id) == 12 and image_id.isdigit()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", help="perform the deletion")
    args = parser.parse_args()

    client = chromadb.PersistentClient(path=settings.DB_PATH)
    collection = client.get_or_create_collection(name="images", metadata={"hnsw:space": "cosine"})

    before = collection.count()
    stray = [i for i in collection.get()["ids"] if not is_coco_id(i)]

    print(f"index size: {before}")
    print(f"stray entries: {len(stray)}")
    for image_id in stray:
        print(f"  {image_id}")

    if not stray:
        return 0

    if not args.apply:
        print("\ndry run, use --apply to actually delete")
        return 0

    collection.delete(ids=stray)
    print(f"\ndeleted {len(stray)}; index size now {collection.count()} (was {before})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
