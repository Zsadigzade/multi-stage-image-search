from dataclasses import dataclass, field

# The three maps a CLIP heatmap response can name. They live here rather than beside
# the encoder or beside the service because both have to agree on them and neither
# should import the other: the encoder is the only thing that knows which map it drew,
# and the service is the only thing that decides whether to cache it.
CLIP_QUERY_CONDITIONAL = "clip-query-conditional"
CLIP_PATCH_SIMILARITY = "clip-patch-similarity"
CLIP_UNCONDITIONAL = "clip-unconditional"


class UnknownImage(LookupError):
    pass


class ImageSpaceUnavailable(RuntimeError):
    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


@dataclass
class RetrievalResult:
    image_id: str
    filename: str
    filepath: str
    retrieval_score: float
    rerank_score: float
    thumbnail_url: str


@dataclass
class RetrievalResponse:
    results: list[RetrievalResult] = field(default_factory=list)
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
