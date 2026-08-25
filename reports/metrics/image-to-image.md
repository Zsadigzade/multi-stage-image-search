# Image → image retrieval

Run 2026-08-25. Protocol: [PART1_PROTOCOL.md](PART1_PROTOCOL.md) §10. Output:
`runs/image-to-image.log`.

`search_image` and `search_image_url` have shipped since the start and had never
been measured. This is the first number.

## Method

- Sample 500 indexed images (seed 42) and query with each one's **stored** ViT-B/32
  embedding — the same vector the served path would produce for that image.
- Drop the query image from its own results. Without this, rank 1 is always the
  query itself and P@10 is inflated by 10 points for free.
- A result is relevant when it shares at least one COCO category with the query
  image, **excluding the 15 head categories** (`person`, `chair`, `car`, `bottle`,
  `cup`, `dining table`, `bowl`, `handbag`, `truck`, `bench`, `book`, `backpack`,
  `cell phone`, `tv`, `clock`). Sharing `person` is true of more than half the
  corpus and would say nothing about retrieval quality.
- 366 of 5000 images carry no non-head category and therefore have no definable
  ground truth here. They are excluded as queries; 4634 remain eligible.
- The same statistic is computed under **random ranking** over the same query
  images, and reported next to it.

## Command

```
python scripts/evaluate_image_search.py --n 500
```

## Result — verbatim

```
index: 5000 images, sha256 3b4ea1d567a37f2d
head categories excluded from relevance: backpack, bench, book, bottle, bowl, car,
cell phone, chair, clock, cup, dining table, handbag, person, truck, tv
eligible query images: 4634/5000

queries: 500 (seed 42), K = 10, pool = 50
condition                   P@10
--------------------------------
image search               72.2%
random ranking              3.9%
ratio                      18.3x
```

## Reading it

Seven of the top ten results share a distinctive object with the query image,
against a base rate of one in twenty-five. The random control is what makes that
readable: 72.2 % on its own could have been the corpus being homogeneous, and at
3.9 % it plainly is not.

This is comfortably the strongest number in this directory. It is also the least
surprising one — image → image is CLIP's easiest task, comparing two vectors
produced by the same encoder from the same kind of input, with none of the
modality gap that text → image has to cross.

## Limits, stated plainly

**The ground truth is derived, not authored.** Nobody looked at a query image and
decided which others are similar to it; category overlap is a proxy for that
judgement. Two photos sharing a `frisbee` are called relevant even if one is a
beach and the other a stadium. The text benchmarks are stronger evidence, because a
COCO caption or an instance label is a human statement about *that image*.

**Category overlap rewards the wrong thing at the margin.** An image containing six
categories has six chances to match, so cluttered scenes score higher than clean
ones for reasons unrelated to retrieval quality.

**Head-category exclusion cuts both ways.** It stops `person` from making
everything relevant, but it also means a genuinely good match between two portraits
scores zero.

**No hold-out.** The query image's own embedding comes from the index, so this
measures "find images near this indexed point". A user uploading a photo of their
own dog is encoding a fresh image at query time, which is a slightly different and
untested path — the encoder is the same, but the input distribution is not COCO.
