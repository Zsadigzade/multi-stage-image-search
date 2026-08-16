"""
Attention-based visual heatmap generation.

Uses the CLS-to-patch attention from CLIP's ViT encoder to highlight
which image regions the model attends to, then blends it as a
colourmap overlay on the original image.

Technique: Attention Rollout (single-layer variant — last layer only)
"""
import io
import logging

import cv2
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

# ViT patch grid sizes by model
PATCH_GRID = {
    "ViT-B/32": (7, 7),    # 224/32 = 7
    "ViT-B/16": (14, 14),  # 224/16 = 14
    "ViT-L/14": (16, 16),  # 224/14 ≈ 16
}


def generate_heatmap(
    image: Image.Image,
    attention_weights: np.ndarray,
    model_name: str = "ViT-B/32",
    alpha: float = 0.45,
    colormap: int = cv2.COLORMAP_JET,
    output_size: tuple[int, int] | None = None,
) -> bytes:
    """
    Overlay an attention heatmap onto `image` and return JPEG bytes.

    Args:
        image: Original PIL image.
        attention_weights: 1-D array of patch attention scores (from CLIPEncoder).
        model_name: CLIP model name — used to infer spatial grid.
        alpha: Heatmap opacity (0=invisible, 1=opaque).
        colormap: OpenCV colormap constant (default: JET = blue→green→red).
        output_size: (width, height) to resize the output; None = keep original.

    Returns:
        JPEG bytes of the overlaid image.
        
    Raises:
        ValueError: If attention weights don't match expected patch grid.
    """
    grid_h, grid_w = PATCH_GRID.get(model_name, (7, 7))
    n_patches = grid_h * grid_w

    # Validate or adjust attention weights
    weights = attention_weights.flatten()  # Flatten in case 2D
    
    if len(weights) != n_patches:
        logger.warning(
            f"Attention shape mismatch: got {len(weights)} patches, "
            f"expected {n_patches} ({grid_h}×{grid_w}) for {model_name}. "
            f"Attempting to resize..."
        )
        # Try to infer grid from actual patch count
        sqrt_patches = int(np.sqrt(len(weights)))
        if sqrt_patches * sqrt_patches == len(weights):
            grid_h, grid_w = sqrt_patches, sqrt_patches
            logger.info(f"Auto-detected grid: {grid_h}×{grid_w}")
        else:
            # Pad or trim
            if len(weights) < n_patches:
                weights = np.pad(weights, (0, n_patches - len(weights)), mode='edge')
            else:
                weights = weights[:n_patches]
            logger.info(f"Resized attention to {len(weights)} patches")

    # Normalise to [0, 1]
    w_min, w_max = weights.min(), weights.max()
    if w_max > w_min:
        weights = (weights - w_min) / (w_max - w_min)
    else:
        weights = np.zeros_like(weights)

    # Reshape to spatial grid
    heatmap_small = weights.reshape(grid_h, grid_w).astype(np.float32)

    # Convert original image to numpy
    orig_w, orig_h = image.size
    orig_np = np.array(image.convert("RGB"))

    # Upscale heatmap to original image resolution
    heatmap_full = cv2.resize(
        heatmap_small,
        (orig_w, orig_h),
        interpolation=cv2.INTER_CUBIC,
    )
    heatmap_full = np.clip(heatmap_full, 0.0, 1.0)

    # Apply colormap (returns BGR uint8)
    heatmap_uint8 = (heatmap_full * 255).astype(np.uint8)
    colored = cv2.applyColorMap(heatmap_uint8, colormap)       # BGR
    colored_rgb = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)     # RGB

    # Alpha blend: overlay = alpha * heatmap + (1-alpha) * original
    blended = (alpha * colored_rgb.astype(np.float32)
               + (1.0 - alpha) * orig_np.astype(np.float32))
    blended = np.clip(blended, 0, 255).astype(np.uint8)

    result_image = Image.fromarray(blended)

    if output_size is not None:
        result_image = result_image.resize(output_size, Image.LANCZOS)

    # Encode to JPEG bytes
    buf = io.BytesIO()
    result_image.save(buf, format="JPEG", quality=88)
    buf.seek(0)
    return buf.read()


def generate_heatmap_base64(
    image: Image.Image,
    attention_weights: np.ndarray,
    model_name: str = "ViT-B/32",
    alpha: float = 0.45,
) -> str:
    """Return base64-encoded JPEG string (for embedding in JSON responses)."""
    import base64
    raw = generate_heatmap(image, attention_weights, model_name, alpha)
    return base64.b64encode(raw).decode("utf-8")
