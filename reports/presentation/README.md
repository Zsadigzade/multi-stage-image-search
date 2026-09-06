# Presentation material

Prepared for the coordinator review. Three documents, each with a different job.

| File | What it is | When to use it |
|---|---|---|
| [`deck.html`](deck.html) | 18-slide presentation, self-contained. Open it in any browser; arrow keys or the buttons move between slides; **Ctrl+P** prints it to PDF, one slide per landscape page. | The 15-minute walk through the project. |
| [`CODE_WALKTHROUGH.md`](CODE_WALKTHROUGH.md) | Every file in the repository: what it does, why it exists, and the one part somebody will stop on. | Held open during the file-by-file code review. |
| [`THEORY_QA.md`](THEORY_QA.md) | ~45 theory and design questions with answers — CLIP, ViT, saliency, HNSW, evaluation methodology, and the uncomfortable ones. | Read the night before; consulted when a question goes deeper than the slides. |

## Rebuilding the deck

`deck.html` is generated. Edit [`deck.src.html`](deck.src.html) and run:

```bash
python reports/presentation/build_deck.py
```

The build embeds the screenshots from `media/` as downscaled data URIs, so the deck stays
a single file that works away from the repository — on another machine, in a PDF, or
hosted. Nothing else is inlined; the fonts come from Google Fonts and fall back to system
faces offline.

## What the deck asserts, and where it comes from

Every figure on a slide traces to a file in [`../metrics/`](../metrics/), which holds one
document per measurement together with its protocol and its raw run output. The three
figures a reviewer is most likely to press on:

- **Recall@K ceiling curve** — `../metrics/recall-ceiling-curve.png`, `notebooks/04_colab_recall_ceiling.ipynb`
- **Pointing-game hit rates with per-stratum controls** — `../metrics/heatmap-localisation.md`
  for the text path, `../metrics/dino-saliency.md` for the image path. **The two are not
  comparable to each other**: one points with a word, the other with a picture.
- **Score distributions and the overlap** — `../metrics/score-scale.md`
- **What the corpus can be asked** — `../metrics/corpus-scope.md`, which is where the
  answer to "why not just use a bigger dataset" lives.

**The deck predates DINOv2 answering image queries and their saliency.** Its slides are
still accurate about the text path, which is most of them; check any image-query or
heatmap slide against `../metrics/dino-saliency.md` before presenting, and rebuild if a
figure has moved.
