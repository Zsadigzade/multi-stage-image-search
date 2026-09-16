import threading
from collections import deque

METRIC_SAMPLES = 200


class SearchMetrics:
    def __init__(self, window: int = METRIC_SAMPLES):
        self.window = window
        self.retrieval_ms: deque[float] = deque(maxlen=window)
        self.rerank_ms: deque[float] = deque(maxlen=window)
        self.total_ms: deque[float] = deque(maxlen=window)
        self.heatmap_ms: deque[float] = deque(maxlen=window)
        self.modes: dict[str, int] = {"text": 0, "image": 0, "similar": 0}
        # A counter increment is a read and a write. Requests are concurrent now.
        self._lock = threading.Lock()

    def record_retrieval(
        self, mode: str, retrieval_ms: float, rerank_ms: float, total_ms: float
    ) -> None:
        with self._lock:
            self.retrieval_ms.append(retrieval_ms)
            self.rerank_ms.append(rerank_ms)
            self.total_ms.append(total_ms)
            if mode in self.modes:
                self.modes[mode] += 1

    def record_heatmap(self, elapsed_ms: float) -> None:
        with self._lock:
            self.heatmap_ms.append(elapsed_ms)

    def samples(self, name: str) -> list[float]:
        with self._lock:
            return list(getattr(self, name, []))
