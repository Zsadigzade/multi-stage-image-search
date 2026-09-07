import hashlib
import threading
from collections import OrderedDict

import numpy as np

CAPACITY = 64
REF_LENGTH = 16


class QueryRefs:
    def __init__(self, capacity: int = CAPACITY):
        self.capacity = capacity
        self._items: OrderedDict[str, np.ndarray] = OrderedDict()
        # pop/insert/popitem and move_to_end are several operations each, and the
        # handlers that call them now run in a threadpool rather than one at a time
        # on the event loop.
        self._lock = threading.Lock()

    def __len__(self) -> int:
        return len(self._items)

    def put(self, embedding) -> str:
        vector = np.asarray(embedding, dtype=np.float32).reshape(-1)
        ref = hashlib.sha256(vector.tobytes()).hexdigest()[:REF_LENGTH]

        with self._lock:
            self._items.pop(ref, None)
            self._items[ref] = vector
            while len(self._items) > self.capacity:
                self._items.popitem(last=False)
        return ref

    def get(self, ref: str | None) -> np.ndarray | None:
        if not ref:
            return None
        with self._lock:
            vector = self._items.get(ref)
            if vector is None:
                return None
            self._items.move_to_end(ref)
        return vector
