import argparse
import json
import os
import random
import sys
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

import chromadb
import clip
import numpy as np
import onnxruntime as ort
import torch
from config import settings
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

ROOT = os.path.join(os.path.dirname(__file__), "..")
REPO = "Xenova/clip-vit-base-patch32"
ARMS = ["text_model_quantized.onnx", "text_model_fp16.onnx", "text_model.onnx"]
PHRASES = os.path.join(ROOT, "eval", "phrase_queries_v1.json")
CAPTIONS = os.path.join(ROOT, "data", "annotations_raw", "annotations", "captions_val2017.json")
OUT = os.path.join(ROOT, "reports", "metrics", "runs", "browser-text-encoder.json")


def _normalise(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def load_queries(indexed: set[str], n_captions: int, seed: int) -> dict[str, list[str]]:
    with open(PHRASES, encoding="utf-8") as f:
        phrases = [q["text"] for q in json.load(f)["queries"]]
    sets = {"phrases": phrases}
    if os.path.isfile(CAPTIONS):
        with open(CAPTIONS, encoding="utf-8") as f:
            coco = json.load(f)
        by_image = defaultdict(list)
        for ann in coco["annotations"]:
            by_image[ann["image_id"]].append(ann["caption"])
        stems = {img["id"]: os.path.splitext(img["file_name"])[0] for img in coco["images"]}
        rng = random.Random(seed)
        captions = [rng.choice(c) for i, c in sorted(by_image.items()) if stems.get(i) in indexed]
        rng.shuffle(captions)
        sets["captions"] = captions[:n_captions]
    return sets


def encode_baseline(texts: list[str]) -> np.ndarray:
    model, _ = clip.load(settings.CLIP_RETRIEVAL_MODEL, device="cpu")
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), 128):
            tokens = clip.tokenize(texts[i : i + 128], truncate=True)
            out.append(model.encode_text(tokens).float().numpy())
    return _normalise(np.concatenate(out))


# One query at a time with no padding: that is what the browser does with a single
# search box, and it keeps padding semantics out of the comparison.
def encode_onnx(arm: str, texts: list[str]) -> np.ndarray:
    tokenizer = Tokenizer.from_file(hf_hub_download(REPO, "tokenizer.json"))
    tokenizer.enable_truncation(77)
    tokenizer.no_padding()
    # onnxruntime 1.24's CPU layer-norm fusion crashes on the fp16 export. Fusions do
    # not change the arithmetic, so every arm runs unfused and stays comparable.
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    session = ort.InferenceSession(hf_hub_download(REPO, f"onnx/{arm}"), options)
    names = {i.name for i in session.get_inputs()}
    output = "text_embeds" if "text_embeds" in {o.name for o in session.get_outputs()} else None

    out = []
    for text in texts:
        ids = np.array([tokenizer.encode(text).ids], dtype=np.int64)
        feed = {"input_ids": ids}
        if "attention_mask" in names:
            feed["attention_mask"] = np.ones_like(ids)
        result = session.run([output] if output else None, feed)[0]
        out.append(result[0].astype(np.float32))
    return _normalise(np.stack(out))


def compare(base: np.ndarray, arm: np.ndarray, images: np.ndarray) -> dict:
    base_rank = np.argsort(-(base @ images.T), axis=1)[:, :10]
    arm_rank = np.argsort(-(arm @ images.T), axis=1)[:, :10]
    overlap = [len(set(a) & set(b)) / 10 for a, b in zip(base_rank, arm_rank, strict=True)]
    return {
        "n": len(base),
        "top1_agreement": float(np.mean(base_rank[:, 0] == arm_rank[:, 0])),
        "top10_overlap": float(np.mean(overlap)),
        "min_embedding_cosine": float(np.min(np.sum(base * arm, axis=1))),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--captions", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    collection = chromadb.PersistentClient(path=settings.DB_PATH).get_collection("images")
    got = collection.get(include=["embeddings"])
    images = _normalise(np.asarray(got["embeddings"], dtype=np.float32))
    print(f"{len(got['ids'])} image vectors")

    sets = load_queries(set(got["ids"]), args.captions, args.seed)
    results: dict[str, dict[str, dict]] = {name: {} for name in sets}
    for name, texts in sets.items():
        base = encode_baseline(texts)
        for arm in ARMS:
            results[name][arm] = compare(base, encode_onnx(arm, texts), images)
            print(name, arm, results[name][arm])

    fp32 = results["phrases"]["text_model.onnx"]
    if fp32["top10_overlap"] < 0.99:
        adopted = None
    else:
        adopted = next(
            (
                arm
                for arm in ARMS
                if results["phrases"][arm]["top1_agreement"] >= 0.98
                and results["phrases"][arm]["top10_overlap"] >= 0.97
            ),
            None,
        )
    payload = {
        "protocol": "reports/metrics/BROWSER_TEXT_ENCODER_PROTOCOL.md",
        "repo": REPO,
        "seed": args.seed,
        "results": results,
        "adopted": adopted,
    }
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=1)
        f.write("\n")
    print("adopted:", adopted)
    return 0


if __name__ == "__main__":
    sys.exit(main())
