from fastapi import HTTPException
from search_engine import SearchEngine

engine: SearchEngine | None = None


def set_engine(new_engine: SearchEngine | None) -> None:
    global engine
    engine = new_engine


def require_engine() -> SearchEngine:
    if engine is None:
        raise HTTPException(status_code=503, detail="Search engine not ready yet.")
    if engine.get_index_size() == 0:
        raise HTTPException(
            status_code=503,
            detail="No images indexed yet. Run the Colab notebook or `python pipeline.py` first.",
        )
    return engine
