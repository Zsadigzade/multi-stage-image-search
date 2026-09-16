import logging
import threading
from pathlib import Path

import clip
import numpy as np
import torch
from PIL import Image
from retrieval_types import CLIP_PATCH_SIMILARITY, CLIP_QUERY_CONDITIONAL, CLIP_UNCONDITIONAL

logger = logging.getLogger(__name__)


PATCH_GRIDS = {
    "ViT-B/32": (7, 7),
    "ViT-B/16": (14, 14),
    "ViT-L/14": (16, 16),
}

GRADCAM_DEPTH = 0.75


PROMPT_TEMPLATES = (
    "a photo of a {}.",
    "a photo of the {}.",
    "a close-up photo of a {}.",
    "a bright photo of a {}.",
    "a cropped photo of a {}.",
    "a photo of a small {}.",
    "a photo of a large {}.",
)
SINGLE_TEMPLATE = PROMPT_TEMPLATES[0]
TEMPLATE_MODES = ("off", "single", "ensemble")


def prompt_variants(text: str, mode: str) -> list[str]:
    if mode == "off":
        return [text]
    if mode == "single":
        return [SINGLE_TEMPLATE.format(text)]
    if mode == "ensemble":
        return [t.format(text) for t in PROMPT_TEMPLATES]
    raise ValueError(f"unknown template mode {mode!r}; expected one of {TEMPLATE_MODES}")


def _configured_template_mode() -> str:
    try:
        from config import settings
    except ImportError:
        import sys

        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from config import settings
    return settings.PROMPT_TEMPLATE_MODE


def _fallback_image_attention(image: Image.Image, model_name: str) -> np.ndarray:
    grid_h, grid_w = PATCH_GRIDS.get(model_name, (7, 7))
    resized = image.convert("L").resize((grid_w, grid_h), Image.Resampling.BICUBIC)
    weights = np.asarray(resized, dtype=np.float32).reshape(-1)
    if weights.max() > weights.min():
        weights = (weights - weights.min()) / (weights.max() - weights.min())
    else:
        weights = np.zeros_like(weights)
    return weights


class CLIPEncoder:
    def __init__(
        self,
        model_name: str = "ViT-B/32",
        device: str | None = None,
        template_mode: str | None = None,
    ):
        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if template_mode is None:
            template_mode = _configured_template_mode()
        if template_mode not in TEMPLATE_MODES:
            raise ValueError(f"unknown template mode {template_mode!r}")
        self.template_mode = template_mode

        logger.info(f"Loading CLIP {model_name} on {self.device} ...")
        self.model, self.preprocess = clip.load(model_name, device=self.device)
        # Every path below that explains an image mutates this shared model: two of
        # them monkeypatch blk.attn.forward or register a hook and remove it in a
        # finally, and one runs backward() on it. Concurrent callers would restore
        # each other's patches and read each other's gradients, so they take turns.
        # Plain forward passes (encode_text, encode_image) are not held here: torch
        # inference on a shared module is safe and those are the common path.
        # Re-entrant because the Grad-CAM path falls back into the other two.
        self._explain_lock = threading.RLock()
        self.model.eval()
        logger.info(f"CLIP {model_name} ready.")

    def encode_text(self, text: str) -> np.ndarray:
        variants = prompt_variants(text, self.template_mode)
        tokens = clip.tokenize(variants, truncate=True).to(self.device)
        with torch.no_grad():
            features = self.model.encode_text(tokens)
            features = features / features.norm(dim=-1, keepdim=True)
            if features.shape[0] > 1:
                features = features.mean(dim=0, keepdim=True)
                features = features / features.norm(dim=-1, keepdim=True)
        return features.cpu().float().numpy()[0]

    def encode_image(self, image: Image.Image) -> np.ndarray:
        tensor = self.preprocess(image).unsqueeze(0).to(self.device)
        with torch.no_grad():
            features = self.model.encode_image(tensor)
            features = features / features.norm(dim=-1, keepdim=True)
        return features.cpu().float().numpy()[0]

    def encode_images_batch(self, images: list[Image.Image], batch_size: int = 32) -> np.ndarray:
        all_features: list[np.ndarray] = []

        for i in range(0, len(images), batch_size):
            batch = images[i : i + batch_size]
            tensors = torch.stack([self.preprocess(img) for img in batch]).to(self.device)
            with torch.no_grad():
                features = self.model.encode_image(tensors)
                features = features / features.norm(dim=-1, keepdim=True)
            all_features.append(features.cpu().float().numpy())

        return np.concatenate(all_features, axis=0)

    def _collect_attention_weights(self, image: Image.Image) -> list[torch.Tensor]:
        with self._explain_lock:
            tensor = self.preprocess(image).unsqueeze(0).to(self.device)
            blocks = list(self.model.visual.transformer.resblocks)
            originals = [blk.attn.forward for blk in blocks]
            attentions: list[torch.Tensor] = []

            def _wrap(original):
                def patched(query, key, value, **kwargs):
                    kwargs["need_weights"] = True
                    try:
                        out = original(query, key, value, average_attn_weights=True, **kwargs)
                    except TypeError:
                        out = original(query, key, value, **kwargs)
                    weights = out[1]
                    if weights is not None:
                        attentions.append(weights.detach().float().cpu()[0])
                    return out

                return patched

            try:
                for blk, original in zip(blocks, originals, strict=True):
                    blk.attn.forward = _wrap(original)
                with torch.no_grad():
                    self.model.encode_image(tensor)
            finally:
                for blk, original in zip(blocks, originals, strict=True):
                    blk.attn.forward = original

            return attentions

    def get_image_attention(self, image: Image.Image) -> np.ndarray:
        attentions = self._collect_attention_weights(image)

        if not attentions:
            logger.warning(
                "No attention weights captured from %s, falling back to brightness, "
                "which does not explain the model.",
                self.model_name,
            )
            return _fallback_image_attention(image, self.model_name)

        rollout: torch.Tensor | None = None
        eye = torch.eye(attentions[0].size(0))
        for a in attentions:
            a_aug = a + eye
            a_aug = a_aug / a_aug.sum(dim=-1, keepdim=True)
            rollout = a_aug if rollout is None else a_aug @ rollout

        return rollout[0, 1:].numpy().astype(float)

    def _patch_embeddings(self, image: Image.Image) -> torch.Tensor | None:
        with self._explain_lock:
            tensor = self.preprocess(image).unsqueeze(0).to(self.device)
            captured: dict[str, torch.Tensor] = {}

            def _hook(module, inputs, output):
                captured["tokens"] = output

            handle = self.model.visual.transformer.register_forward_hook(_hook)
            try:
                with torch.no_grad():
                    self.model.encode_image(tensor)
            finally:
                handle.remove()

            tokens = captured.get("tokens")
            if tokens is None:
                return None

            visual = self.model.visual
            with torch.no_grad():
                x = tokens.permute(1, 0, 2)
                x = visual.ln_post(x)
                if visual.proj is not None:
                    x = x @ visual.proj
                x = x[0, 1:]
                x = x / x.norm(dim=-1, keepdim=True).clamp_min(1e-8)

            return x.float().cpu()

    def get_query_conditional_attention(self, image: Image.Image, query: str) -> np.ndarray:
        return self.explain_query(image, query)[0]

    def explain_query(self, image: Image.Image, query: str) -> tuple[np.ndarray, str]:
        """The map, and the method that actually produced it.

        These are not always the same and the difference used to be invisible. Grad-CAM
        falls back twice here *without raising* -- to patch similarity when the backward
        pass throws or captures no gradient, and to the unconditional rollout when the
        patch embeddings cannot be read -- so a caller that only caught the raising path
        saw a normal return and reported all three as the query-conditional map. The
        service then cached the substitute under the asked-for key, which makes one
        transient failure permanent and unfalsifiable.

        The unconditional rollout is measured at 51.0% against a 50.4% random-patch
        control on large objects. Reporting it as the map measured at 80.5% is the
        difference between an explanation and a decoration.

        The lock is re-entrant because both fallbacks re-enter it: patch similarity goes
        through `_patch_embeddings` and the rollout through `get_image_attention`, and
        all three mutate the same shared model.
        """
        with self._explain_lock:
            blocks = self.model.visual.transformer.resblocks
            layer = max(0, min(len(blocks) - 1, int(len(blocks) * GRADCAM_DEPTH)))

            image_tensor = self.preprocess(image).unsqueeze(0).to(self.device)
            text_tokens = clip.tokenize([query], truncate=True).to(self.device)

            captured: dict[str, torch.Tensor] = {}

            def _hook(module, inputs, output):
                output.retain_grad()
                captured["tokens"] = output

            handle = blocks[layer].register_forward_hook(_hook)
            try:
                self.model.zero_grad(set_to_none=True)
                with torch.enable_grad():
                    image_features = self.model.encode_image(image_tensor)
                    text_features = self.model.encode_text(text_tokens)
                    image_features = image_features / image_features.norm(dim=-1, keepdim=True)
                    text_features = text_features / text_features.norm(dim=-1, keepdim=True)
                    similarity = (image_features @ text_features.T).squeeze()
                    similarity.backward()
            except Exception as exc:
                logger.warning(f"Grad-CAM failed ({exc}); falling back to patch similarity.")
                return self._explain_by_patch_similarity(image, query)
            finally:
                handle.remove()
                self.model.zero_grad(set_to_none=True)

            tokens = captured.get("tokens")
            if tokens is None or tokens.grad is None:
                logger.warning("No Grad-CAM activations captured; using patch similarity.")
                return self._explain_by_patch_similarity(image, query)

            cam = (tokens.grad * tokens).sum(dim=-1)[:, 0].detach()
            cam = cam[1:]

            positive = cam.clamp(min=0)
            if float(positive.max()) <= 0:
                positive = cam

            return positive.float().cpu().numpy().astype(float), CLIP_QUERY_CONDITIONAL

    def _patch_similarity(self, image: Image.Image, query: str) -> np.ndarray:
        return self._explain_by_patch_similarity(image, query)[0]

    def _explain_by_patch_similarity(
        self, image: Image.Image, query: str
    ) -> tuple[np.ndarray, str]:
        patches = self._patch_embeddings(image)
        if patches is None:
            logger.warning("Could not read patch embeddings; falling back to rollout.")
            return self.get_image_attention(image), CLIP_UNCONDITIONAL

        query_emb = torch.from_numpy(self.encode_text(query)).float()
        return (patches @ query_emb).numpy().astype(float), CLIP_PATCH_SIMILARITY
