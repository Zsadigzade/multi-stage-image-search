#!/usr/bin/env python
"""
Prove the stale data/ directories hold nothing the live index and thumbnail pair
lack, before anything is moved. Read-only sqlite throughout -- takes no write
lock, so it cannot collide with whoever owns the runtime.

Deletion here is irreversible: none of these directories are in git.
"""

from __future__ import annotations

import os
import sqlite3
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Where the candidate directories live. Defaults to data/ itself; pass the
# quarantine directory to re-run the same proof before deleting it for good:
#
#   python scripts/verify_data_cleanup.py <quarantine-dir>
DATA = os.path.join(ROOT, "data")
CANDIDATE_DIR = sys.argv[1] if len(sys.argv) > 1 else DATA


def ids_from_chroma(db_dir: str) -> tuple[set[str], list[str]]:
    """Return the set of embedding ids and the collection names in a chroma dir."""
    path = os.path.join(db_dir, "chroma.sqlite3")
    if not os.path.exists(path):
        return set(), []
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        cols = [n for (_, n) in con.execute("select id, name from collections")]
        ids = {r[0] for r in con.execute("select embedding_id from embeddings")}
        return ids, cols
    finally:
        con.close()


def files(d: str) -> set[str]:
    return set(os.listdir(d)) if os.path.isdir(d) else set()


def main() -> int:
    live_db = os.path.join(DATA, "chroma_db")
    live_ids, live_cols = ids_from_chroma(live_db)
    live_thumbs = files(os.path.join(DATA, "thumbnails"))

    print("== LIVE PAIR ==")
    print(f"data/chroma_db collections : {live_cols}")
    print(f"data/chroma_db embedding ids: {len(live_ids)}")
    print(f"data/thumbnails files       : {len(live_thumbs)}")

    thumb_stems = {os.path.splitext(f)[0] for f in live_thumbs}
    missing_thumb = sorted(live_ids - thumb_stems)
    orphan_thumb = sorted(thumb_stems - live_ids)
    print(f"ids with no thumbnail       : {len(missing_thumb)} {missing_thumb[:5]}")
    print(f"thumbnails with no id       : {len(orphan_thumb)} {orphan_thumb[:5]}")

    ok = (
        len(live_ids) == 5000
        and len(live_thumbs) == 5000
        and not missing_thumb
        and not orphan_thumb
    )
    print(f"LIVE PAIR CONSISTENT        : {ok}")
    print()

    candidates = sorted(
        d
        for d in os.listdir(CANDIDATE_DIR)
        if os.path.isdir(os.path.join(CANDIDATE_DIR, d))
        and ("_backup_" in d or "_imported_" in d or d.startswith("_orphan_uploads"))
    )

    print(f"== CANDIDATES in {CANDIDATE_DIR} ==")
    all_safe = True
    for name in candidates:
        d = os.path.join(CANDIDATE_DIR, name)
        if name.startswith("chroma_db"):
            ids, cols = ids_from_chroma(d)
            extra = ids - live_ids
            print(f"{name}")
            print(
                f"  collections={cols} ids={len(ids)} not-in-live={len(extra)} {sorted(extra)[:5]}"
            )
            if extra:
                all_safe = False
        else:
            fs = files(d)
            extra = fs - live_thumbs
            print(f"{name}")
            print(f"  files={len(fs)} not-in-live={len(extra)} {sorted(extra)[:5]}")
            if extra:
                all_safe = False

    print()
    print(f"ALL CANDIDATES ARE SUBSETS OF THE LIVE PAIR: {all_safe}")
    return 0 if (ok and all_safe) else 1


if __name__ == "__main__":
    sys.exit(main())
