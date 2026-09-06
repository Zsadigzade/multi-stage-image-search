import logging

import numpy as np
import torch
from PIL import Image

logger = logging.getLogger(__name__)

DINOV2_INPUT = 224
DINOV2_RESIZE_SHORT = 256
DINOV2_PATCH_GRID = (16, 16)


def _l2(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.maximum(norms, 1e-12)


class DinoEncoder:
    def __init__(self, model_name: str = "facebook/dinov2-base", device: str = "cpu"):
        from transformers import AutoImageProcessor, AutoModel

        self.model_name = model_name
        self.device = device
        self.processor = AutoImageProcessor.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(device).eval()
        self.dim = int(self.model.config.hidden_size)
        self.patch_grid = DINOV2_PATCH_GRID
        logger.info(f"Loaded {model_name} on {device}, {self.dim}-D")

    def _forward(self, images: list[Image.Image]) -> torch.Tensor:
        inputs = self.processor(images=images, return_tensors="pt").to(self.device)
        with torch.no_grad():
            return self.model(**inputs).last_hidden_state

    def encode_image(self, image: Image.Image) -> np.ndarray:
        return self.encode_images_batch([image])[0]

    def encode_images_batch(self, images: list[Image.Image], batch_size: int = 32) -> np.ndarray:
        out = []
        for start in range(0, len(images), batch_size):
            tokens = self._forward(images[start : start + batch_size])
            out.append(tokens[:, 0].cpu().numpy())
        return _l2(np.concatenate(out).astype(np.float32))

    def compute_similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        return float(
            np.dot(_l2(np.asarray(a, dtype=np.float32)), _l2(np.asarray(b, dtype=np.float32)))
        )

    def patch_tokens(self, image: Image.Image) -> np.ndarray:
        return _l2(self._forward([image])[0][1:].cpu().numpy().astype(np.float32))

    def patch_similarity(self, image: Image.Image, reference: np.ndarray) -> np.ndarray:
        reference = np.asarray(reference, dtype=np.float32)
        if reference.ndim == 1:
            reference = reference.reshape(1, -1)
        scores = (self.patch_tokens(image) @ _l2(reference).T).max(axis=1)
        return scores - float(scores.mean())

    def patch_correspondence(self, image: Image.Image, other: Image.Image) -> np.ndarray:
        return self.patch_similarity(image, self.patch_tokens(other))

    def explain_pair(self, image: Image.Image, other: Image.Image) -> np.ndarray:
        return self.patch_similarity(image, self.encode_image(other))
