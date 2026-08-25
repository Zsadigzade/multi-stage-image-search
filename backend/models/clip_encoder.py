"""
CLIP Encoder: wraps OpenAI CLIP for both image and text embedding.

Stage 1 (retrieval): ViT-B/32 — fast, ~340MB
Stage 2 (reranking): ViT-L/14 — more accurate, ~600MB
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

# Which transformer block Grad-CAM reads, as a fraction of depth. Measured on
# COCO samples: blocks around 0.75 depth localise the queried object, the last
# blocks give a zero or inverted map, and early blocks are close to noise.
GRADCAM_DEPTH = 0.75


# Prompt templating. CLIP was trained on captions, not on bare nouns, so the
# published zero-shot numbers wrap the class name in a sentence and average
# several wordings. A subset of the OpenAI ImageNet prompt set, chosen to vary
# framing and scale without asserting anything about the image.
#
# Off by default: whether it helps *this* index and *these* queries is a
# measured question, not an assumption. See reports/metrics/prompt-template.md.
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
    """
    Expand a query into the strings that will actually be tokenized.

    One source of truth for the backend and the evaluator: a templating result
    measured offline has to describe the strings the served path really encodes.
    """
    if mode == "off":
        return [text]
    if mode == "single":
        return [SINGLE_TEMPLATE.format(text)]
    if mode == "ensemble":
        return [t.format(text) for t in PROMPT_TEMPLATES]
    raise ValueError(f"unknown template mode {mode!r}; expected one of {TEMPLATE_MODES}")


def _configured_template_mode() -> str:
    """
    Read the default mode from settings.

    `backend/` is on sys.path when the app runs but not when this module is
    imported as `backend.models.clip_encoder`, so the fallback puts it there
    rather than quietly defaulting -- a silent default here would mean the
    served path stopped templating and no test would notice.
    """
    try:
        from config import settings
    except ImportError:
        import sys

        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from config import settings
    return settings.PROMPT_TEMPLATE_MODE


def _fallback_image_attention(image: Image.Image, model_name: str) -> np.ndarray:
    """
    Last-resort saliency when the ViT internals cannot be read.

    This is NOT attention — it is the image's own luminance, downsampled to the
    patch grid. It exists only so the endpoint degrades instead of erroring, and
    callers log a warning when it is used.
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
        # Explicit argument wins so the evaluator can sweep the three conditions
        # in one process without mutating global settings.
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
        """
        Return a normalised 512-D (ViT-B/32) or 768-D (ViT-L/14) vector.

        Under a templating mode the query is expanded into several sentences,
        each encoded, and the unit vectors averaged before a final renormalise —
        the standard CLIP prompt ensemble. With the mode off (the default) this
        is one tokenize of the raw string, as it always was.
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

    def encode_images_batch(
        self, images: list[Image.Image], batch_size: int = 32
    ) -> np.ndarray:
        """Encode a list of PIL images, returning shape (N, D)."""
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
    # CLIP similarity score (proper, using logit_scale)
    # ------------------------------------------------------------------

    def compute_similarity(
        self, text_embedding: np.ndarray, image_embedding: np.ndarray
    ) -> float:
        """
        Compute CLIP's native similarity (logit-scaled cosine) between
        a text and image embedding. Higher = more relevant.
        """
        t = torch.from_numpy(text_embedding).unsqueeze(0).to(self.device)
        i = torch.from_numpy(image_embedding).unsqueeze(0).to(self.device)
        logit_scale = self.model.logit_scale.exp()
        with torch.no_grad():
            score = (logit_scale * (t @ i.T)).item()
        return float(score)

    def compute_similarities_batch(
        self, text_embedding: np.ndarray, image_embeddings: np.ndarray
    ) -> np.ndarray:
        """
        Vectorised version: returns shape (N,) of similarity scores.
        Used during reranking to score all top-K candidates at once.
        """
        t = torch.from_numpy(text_embedding).unsqueeze(0).to(self.device)    # (1, D)
        imgs = torch.from_numpy(image_embeddings).to(self.device)             # (N, D)
        logit_scale = self.model.logit_scale.exp()
        with torch.no_grad():
            scores = (logit_scale * (t @ imgs.T)).squeeze(0)                  # (N,)
        return scores.cpu().float().numpy()

    # ------------------------------------------------------------------
    # Patch-level attention (for heatmaps)
    # ------------------------------------------------------------------

    def _collect_attention_weights(self, image: Image.Image) -> list[torch.Tensor]:
        """
        Run the visual encoder and capture the per-layer attention matrices.

        CLIP's `ResidualAttentionBlock.attention()` hardcodes `need_weights=False`,
        so `nn.MultiheadAttention` returns `(output, None)` and a plain forward hook
        can never see the weights. We temporarily wrap each block's `attn.forward`
        to force `need_weights=True`, then restore the originals.

        Returns a list of (L, L) head-averaged attention matrices, one per layer.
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
                    # torch < 1.11 has no average_attn_weights; it averages by default
                    out = original(query, key, value, **kwargs)
                weights = out[1]
                if weights is not None:
                    # (batch, L, S) with batch == 1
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
        """
        Query-agnostic saliency via multi-layer Attention Rollout
        (Abnar & Zuidema, 2020) over the CLIP ViT.

        Per layer: average heads, add the identity to account for the residual
        stream, renormalise rows. Then compose layers as
        Ã = A_L · A_{L-1} · … · A_1 and read row 0 (the CLS token) to get how
        much each input patch contributes to the pooled image embedding.

        Returns shape (num_patches,) — 49 for ViT-B/32, 256 for ViT-L/14.
        """
        attentions = self._collect_attention_weights(image)

        if not attentions:
            logger.warning(
                "No attention weights captured from %s — falling back to luminance "
                "saliency, which does NOT explain the model.",
                self.model_name,
            )
            return _fallback_image_attention(image, self.model_name)

        rollout: torch.Tensor | None = None
        eye = torch.eye(attentions[0].size(0))
        for a in attentions:
            a_aug = a + eye
            a_aug = a_aug / a_aug.sum(dim=-1, keepdim=True)
            rollout = a_aug if rollout is None else a_aug @ rollout

        # Row 0 is the CLS token; columns 1: are the image patches.
        return rollout[0, 1:].numpy().astype(float)

    def _patch_embeddings(self, image: Image.Image) -> torch.Tensor | None:
        """
        Per-patch embeddings projected into CLIP's joint image-text space.

        `VisionTransformer.forward` pools to the CLS token *before* applying
        `ln_post` and `proj`, discarding the spatial tokens. We hook the
        transformer output (LND), then apply `ln_post` and `proj` to *every*
        token instead of only CLS — giving each patch a vector directly
        comparable to a text embedding.

        Returns (num_patches, D), L2-normalised, or None if the hook saw nothing.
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
            x = tokens.permute(1, 0, 2)          # LND -> NLD
            x = visual.ln_post(x)                # applied to all tokens, not just CLS
            if visual.proj is not None:
                x = x @ visual.proj
            x = x[0, 1:]                         # drop CLS -> (num_patches, D)
            x = x / x.norm(dim=-1, keepdim=True).clamp_min(1e-8)

        return x.float().cpu()

    def get_query_conditional_attention(
        self, image: Image.Image, query: str
    ) -> np.ndarray:
        """
        Query-conditional relevance map via Grad-CAM on the visual transformer.

        Backpropagates the image-text cosine similarity to an intermediate block's
        token activations and weights each patch by grad · activation. Because the
        gradient comes from the similarity to *this* query, the map changes with
        the query — that is the whole point of the feature.

        Two details that are easy to get wrong:

        - The layer must be intermediate. `VisionTransformer.forward` pools only
          the CLS token, so at the final block the patch tokens feed nothing
          downstream and their gradient is exactly zero — a last-layer Grad-CAM
          here returns an all-zero map. `GRADCAM_DEPTH` picks a block that still
          influences CLS through later attention.
        - Negative relevance is clipped, but if that empties the map (the query
          matches nothing in the image) the unclipped signal is returned rather
          than a flat image.

        Returns shape (num_patches,); the renderer min-max normalises it.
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

        # tokens: (L, batch, D) in LND layout; index 0 along L is the CLS token.
        cam = (tokens.grad * tokens).sum(dim=-1)[:, 0].detach()
        cam = cam[1:]

        positive = cam.clamp(min=0)
        if float(positive.max()) <= 0:
            positive = cam

        return positive.float().cpu().numpy().astype(float)

    def _patch_similarity(self, image: Image.Image, query: str) -> np.ndarray:
        """
        Fallback relevance map: cosine similarity between each projected patch
        token and the query embedding.

        Query-conditional and cheap, but noticeably noisier than Grad-CAM — CLIP
        only ever trains the CLS token for the joint space, so patch tokens carry
        a large query-agnostic component that can invert the map. Used only when
        Grad-CAM is unavailable.
        """
        patches = self._patch_embeddings(image)
        if patches is None:
            logger.warning("Could not read patch embeddings; falling back to rollout.")
            return self.get_image_attention(image)

        query_emb = torch.from_numpy(self.encode_text(query)).float()
        return (patches @ query_emb).numpy().astype(float)
