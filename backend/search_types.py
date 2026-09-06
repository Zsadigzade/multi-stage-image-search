from dataclasses import dataclass, field


class UnknownImage(LookupError):
    pass


class ImageSpaceUnavailable(RuntimeError):
    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


@dataclass
class SearchResult:
    image_id: str
    filename: str
    filepath: str
    retrieval_score: float
    rerank_score: float
    thumbnail_url: str


@dataclass
class SearchResponse:
    results: list[SearchResult] = field(default_factory=list)
    total_candidates: int = 0
    retrieval_ms: float = 0.0
    rerank_ms: float = 0.0
    total_ms: float = 0.0
    query_ref: str | None = None


@dataclass
class HeatmapResult:
    image_base64: str
    localised: bool
    reason: str | None = None
    method: str = "clip-query-conditional"
    model: str = ""
