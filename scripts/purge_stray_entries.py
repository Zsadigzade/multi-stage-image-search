import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

import chromadb
from config import settings


def is_coco_id(image_id: str) -> bool:
    return len(image_id) == 12 and image_id.isdigit()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Remove index entries that got in through image upload searches."
    )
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
