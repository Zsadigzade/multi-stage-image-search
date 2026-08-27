"""Wrapper around OpenAI CLIP for encoding text and images.

Stage 1 uses ViT-B/32, which is fast and about 340MB.
Stage 2 would use ViT-L/14, which is better but about 600MB.
"""

import logging
from pathlib import Path

import clip
import numpy as np
import torch
from PIL import Image

logger = logging.getLogger(__name__)


PATCH_GRIDS = {
    "ViT-B/32": (7, 7),
    "ViT-B/16": (14, 14),
    "ViT-L/14": (16, 16),
}

# Which transformer block Grad-CAM reads from, as a fraction of the depth. I
# tried this on COCO images: around 0.75 the map points at the right object, the
# last blocks give an empty or inverted map, and the early blocks are noise.
GRADCAM_DEPTH = 0.75


# CLIP was trained on captions, not single words, so the published zero-shot
# results put the word in a sentence and average a few wordings. These are a few
# of the OpenAI ImageNet prompts. Off by default, see the config comment.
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
    """Turn a query into the strings that actually get tokenized.

    The backend and the evaluator both call this, so a measurement of templating
    describes the same strings the real search uses.
    """
    if mode == "off":
        return [text]
    if mode == "single":
        return [SINGLE_TEMPLATE.format(text)]
    if mode == "ensemble":
        return [t.format(text) for t in PROMPT_TEMPLATES]
    raise ValueError(f"unknown template mode {mode!r}; expected one of {TEMPLATE_MODES}")


def _configured_template_mode() -> str:
    """Read the default mode out of the settings.

    backend/ is on sys.path when the server runs but not when this file is
    imported as backend.models.clip_encoder, so add it instead of silently
    picking a default that would not match what the server does.
    """
    try:
        from config import settings
    except ImportError:
        import sys

        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from config import settings
    return settings.PROMPT_TEMPLATE_MODE


def _fallback_image_attention(image: Image.Image, model_name: str) -> np.ndarray:
    """Last resort when the attention weights cannot be read at all.

    This is not attention. It is just the brightness of the image shrunk to the
    patch grid, so the endpoint returns something instead of failing. Callers log
    a warning when it happens, because the picture would not explain the model.
    """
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
        # An explicit argument wins, so the evaluator can test all three modes in
        # one run without changing the global settings.
        if template_mode is None:
            template_mode = _configured_template_mode()
        if template_mode not in TEMPLATE_MODES:
            raise ValueError(f"unknown template mode {template_mode!r}")
        self.template_mode = template_mode

        logger.info(f"Loading CLIP {model_name} on {self.device} ...")
        self.model, self.preprocess = clip.load(model_name, device=self.device)
        self.model.eval()
        logger.info(f"CLIP {model_name} ready.")

    # ------------------------------------------------------------------
    # Text
    # ------------------------------------------------------------------

    def encode_text(self, text: str) -> np.ndarray:
        """Encode a query into a normalised vector, 512-D or 768-D by model.

        In a templating mode the query becomes several sentences, each one is
        encoded, and the vectors are averaged and normalised again. With the mode
        off, which is the default, the raw string is encoded once.
        """
        variants = prompt_variants(text, self.template_mode)
        tokens = clip.tokenize(variants, truncate=True).to(self.device)
        with torch.no_grad():
            features = self.model.encode_text(tokens)
            features = features / features.norm(dim=-1, keepdim=True)
            if features.shape[0] > 1:
                features = features.mean(dim=0, keepdim=True)
                features = features / features.norm(dim=-1, keepdim=True)
        return features.cpu().float().numpy()[0]

    # ------------------------------------------------------------------
    # Image
    # ------------------------------------------------------------------

    def encode_image(self, image: Image.Image) -> np.ndarray:
        """Encode a single PIL image."""
        tensor = self.preprocess(image).unsqueeze(0).to(self.device)
        with torch.no_grad():
            features = self.model.encode_image(tensor)
            features = features / features.norm(dim=-1, keepdim=True)
        return features.cpu().float().numpy()[0]

    def encode_images_batch(self, images: list[Image.Image], batch_size: int = 32) -> np.ndarray:
        """Encode several images at once. Returns shape (N, D)."""
        all_features: list[np.ndarray] = []

        for i in range(0, len(images), batch_size):
            batch = images[i : i + batch_size]
            tensors = torch.stack([self.preprocess(img) for img in batch]).to(self.device)
            with torch.no_grad():
                features = self.model.encode_image(tensors)
                features = features / features.norm(dim=-1, keepdim=True)
            all_features.append(features.cpu().float().numpy())

        return np.concatenate(all_features, axis=0)

    def encode_image_path(self, path: str | Path) -> np.ndarray:
        img = Image.open(path).convert("RGB")
        return self.encode_image(img)

    # ------------------------------------------------------------------
    # Similarity scores
    # ------------------------------------------------------------------

    def compute_similarity(self, text_embedding: np.ndarray, image_embedding: np.ndarray) -> float:
        """CLIP's own similarity score between a text and an image. Higher is better."""
        t = torch.from_numpy(text_embedding).unsqueeze(0).to(self.device)
        i = torch.from_numpy(image_embedding).unsqueeze(0).to(self.device)
        logit_scale = self.model.logit_scale.exp()
        with torch.no_grad():
            score = (logit_scale * (t @ i.T)).item()
        return float(score)

    def compute_similarities_batch(
        self, text_embedding: np.ndarray, image_embeddings: np.ndarray
    ) -> np.ndarray:
        """Same thing for many images at once. Returns shape (N,)."""
        t = torch.from_numpy(text_embedding).unsqueeze(0).to(self.device)
        imgs = torch.from_numpy(image_embeddings).to(self.device)
        logit_scale = self.model.logit_scale.exp()
        with torch.no_grad():
            scores = (logit_scale * (t @ imgs.T)).squeeze(0)
        return scores.cpu().float().numpy()

    # ------------------------------------------------------------------
    # Attention over patches, used for the heatmaps
    # ------------------------------------------------------------------

    def _collect_attention_weights(self, image: Image.Image) -> list[torch.Tensor]:
        """Encode the image and grab the attention matrix of every layer.

        This cannot be done with a normal forward hook. CLIP's attention blocks
        call MultiheadAttention with need_weights=False, so the weights are thrown
        away before a hook could see them and the hook only gets None. Instead we
        swap each block's attn.forward for a wrapper that turns need_weights back
        on, run the model, then put the original functions back.

        Returns one (L, L) matrix per layer, averaged over the heads.
        """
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
                    # Older torch has no average_attn_weights and averages anyway.
                    out = original(query, key, value, **kwargs)
                weights = out[1]
                if weights is not None:
                    # Shape is (batch, L, S) and the batch is always 1 here.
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
        """Attention Rollout (Abnar and Zuidema, 2020). Does not use the query.

        For each layer: average the heads, add the identity matrix because of the
        residual connection, then normalise the rows. Multiply the layers together
        and read row 0, which is the CLS token, to see how much each patch fed
        into the final image vector.

        Returns one score per patch, so 49 for ViT-B/32 and 256 for ViT-L/14.
        """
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

        # Row 0 is the CLS token and everything after column 0 is a patch.
        return rollout[0, 1:].numpy().astype(float)

    def _patch_embeddings(self, image: Image.Image) -> torch.Tensor | None:
        """One embedding per patch, in the same space as the text embeddings.

        CLIP normally keeps only the CLS token before the last two steps, ln_post
        and proj, and throws the patch tokens away. So we hook the transformer
        output and run those two steps on every token instead of only on CLS.

        Returns (num_patches, D) normalised, or None if the hook caught nothing.
        """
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
            x = tokens.permute(1, 0, 2)  # LND to NLD
            x = visual.ln_post(x)  # on all tokens, not only CLS
            if visual.proj is not None:
                x = x @ visual.proj
            x = x[0, 1:]  # drop CLS, leaving (num_patches, D)
            x = x / x.norm(dim=-1, keepdim=True).clamp_min(1e-8)

        return x.float().cpu()

    def get_query_conditional_attention(self, image: Image.Image, query: str) -> np.ndarray:
        """Grad-CAM on the vision transformer. This one does depend on the query.

        It computes the cosine similarity between the image and the query, calls
        backward, and scores each patch by gradient times activation. The gradient
        comes from this query, so a different query gives a different map, which is
        the whole point of the feature.

        Two things here are easy to get wrong:

        - The layer has to be somewhere in the middle. CLIP only keeps the CLS
          token at the end, so in the last block the patch tokens feed nothing and
          their gradient is exactly zero, which gives a completely empty map.
          GRADCAM_DEPTH picks a block that still reaches CLS through later layers.
        - Negative scores are clipped away, but if that leaves nothing at all,
          which happens when the query matches none of the image, return the
          unclipped values instead of a flat picture.

        Returns one score per patch. attention_viz normalises them.
        """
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
            return self._patch_similarity(image, query)
        finally:
            handle.remove()
            self.model.zero_grad(set_to_none=True)

        tokens = captured.get("tokens")
        if tokens is None or tokens.grad is None:
            logger.warning("No Grad-CAM activations captured; using patch similarity.")
            return self._patch_similarity(image, query)

        # tokens is (L, batch, D) and position 0 along L is the CLS token.
        cam = (tokens.grad * tokens).sum(dim=-1)[:, 0].detach()
        cam = cam[1:]

        positive = cam.clamp(min=0)
        if float(positive.max()) <= 0:
            positive = cam

        return positive.float().cpu().numpy().astype(float)

    def _patch_similarity(self, image: Image.Image, query: str) -> np.ndarray:
        """Backup map: cosine similarity between each patch and the query.

        It is cheap and it does depend on the query, but it is much noisier than
        Grad-CAM. CLIP only ever trains the CLS token for the shared space, so the
        patch vectors carry a lot that has nothing to do with the query and the map
        can even come out inverted. Only used when Grad-CAM fails.
        """
        patches = self._patch_embeddings(image)
        if patches is None:
            logger.warning("Could not read patch embeddings; falling back to rollout.")
            return self.get_image_attention(image)

        query_emb = torch.from_numpy(self.encode_text(query)).float()
        return (patches @ query_emb).numpy().astype(float)
