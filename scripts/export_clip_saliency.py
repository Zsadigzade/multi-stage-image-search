#!/usr/bin/env python

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

import numpy as np
import torch
from models.clip_encoder import GRADCAM_DEPTH
from PIL import Image
from torch.func import jvp, vmap
from torch.nn.attention import SDPBackend, sdpa_kernel

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = ROOT / "data" / "pages" / "maps" / "clip"


# explain_query draws cam[p] = sum_c tokens[p, c] * d(v . t)/d tokens[p, c], where v and t
# are unit vectors and tokens is the output of the block at GRADCAM_DEPTH. The gradient
# is J^T t, linear in t, so cam = basis @ t for a basis that depends on the image alone:
# basis[p, k] is the derivative of v_k along tokens restricted to patch p. A browser has
# no autograd, but with the basis it can draw the same map for any query.
#
# Forward mode, one tangent per patch, because there are 49 patches and 512 output
# dimensions. Images in a batch never attend to one another, so one tangent can carry
# patch p of every image at once. The math attention kernel is forced because the CPU
# flash kernel has no forward-mode derivative; it computes the same values.
def saliency_basis(encoder, images: list[Image.Image]) -> np.ndarray:
    visual = encoder.model.visual
    blocks = visual.transformer.resblocks
    layer = max(0, min(len(blocks) - 1, int(len(blocks) * GRADCAM_DEPTH)))
    captured: dict[str, torch.Tensor] = {}

    def _hook(module, inputs, output):
        captured["tokens"] = output

    def _tail(x: torch.Tensor) -> torch.Tensor:
        for block in blocks[layer + 1 :]:
            x = block(x)
        x = visual.ln_post(x.permute(1, 0, 2)[:, 0, :]) @ visual.proj
        return x / x.norm(dim=-1, keepdim=True)

    batch = torch.stack([encoder.preprocess(image) for image in images]).to(encoder.device)
    handle = blocks[layer].register_forward_hook(_hook)
    try:
        with torch.no_grad():
            encoder.model.encode_image(batch)
    finally:
        handle.remove()

    tokens = captured["tokens"]
    patches = tokens.shape[0] - 1
    tangents = torch.zeros((patches,) + tokens.shape, dtype=tokens.dtype, device=tokens.device)
    index = torch.arange(patches, device=tokens.device)
    tangents[index, index + 1] = tokens[1:]

    with torch.no_grad(), sdpa_kernel(SDPBackend.MATH):
        derivative = vmap(lambda tangent: jvp(_tail, (tokens,), (tangent,))[1])(tangents)

    return derivative.permute(1, 0, 2).float().cpu().numpy()


def main() -> int:
    parser = argparse.ArgumentParser(description="Precompute the CLIP saliency basis per image.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()

    import chromadb
    from config import settings
    from models.clip_encoder import CLIPEncoder

    encoder = CLIPEncoder(model_name=settings.CLIP_RETRIEVAL_MODEL, device="cpu")
    got = (
        chromadb.PersistentClient(path=settings.DB_PATH)
        .get_collection("images")
        .get(include=["metadatas"])
    )
    rows = sorted(zip(got["ids"], got["metadatas"], strict=True), key=lambda r: r[0])
    if args.limit:
        rows = rows[: args.limit]
    todo = [(i, m) for i, m in rows if not (args.out / f"{i}.f16").exists()]

    args.out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    for start in range(0, len(todo), args.batch):
        chunk = todo[start : start + args.batch]
        images = [
            Image.open(Path(settings.THUMBNAILS_DIR) / str(m.get("filename", f"{i}.jpg"))).convert(
                "RGB"
            )
            for i, m in chunk
        ]
        for (image_id, _), basis in zip(chunk, saliency_basis(encoder, images), strict=True):
            basis.astype("<f2").tofile(args.out / f"{image_id}.f16")
        done = start + len(chunk)
        rate = (time.time() - started) / done
        print(
            f"{done}/{len(todo)}  {rate:.3f} s/image  eta {rate * (len(todo) - done) / 60:.0f} min"
        )
    print(f"done: {len(todo)} images in {(time.time() - started) / 60:.1f} min")
    return 0


if __name__ == "__main__":
    sys.exit(main())
