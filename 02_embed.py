"""
02_embed.py — Generate all-mpnet-base-v2 embeddings for the 100K product corpus.

Run:
    python 02_embed.py

Prerequisites:
    Run 01_prepare_data.py first.

Output files:
    data/embeddings_100k.npy   — float32 array of shape (N, 768)

Notes:
    - On CPU with batch size 256, expect ~20-40 minutes for 100K records.
    - Set EMBEDDING_DEVICE = "cuda" in config.py if you have a GPU (~3-5 min).
    - Embeddings are L2-normalised (unit vectors), compatible with cosine similarity.
    - The row index matches the 'idx' field in metadata_100k.csv.
"""

import json
import numpy as np
from pathlib import Path
from tqdm import tqdm
from sentence_transformers import SentenceTransformer

from config import (
    CLEAN_JSONL, EMBEDDINGS_NPY, DATA_DIR,
    EMBEDDING_MODEL, EMBEDDING_DIM, EMBEDDING_BATCH, EMBEDDING_DEVICE
)


def load_texts(path: Path) -> tuple[list[str], list[int]]:
    """
    Load texts and their integer indices from the clean JSONL.
    Returns (texts, indices) — indices must be contiguous 0..N-1.
    """
    texts, indices = [], []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            texts.append(rec["text"])
            indices.append(rec["idx"])
    return texts, indices


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Loading texts from {CLEAN_JSONL} ...")
    texts, indices = load_texts(CLEAN_JSONL)
    N = len(texts)
    print(f"  {N:,} records loaded.")

    # Sanity check: indices must be 0..N-1
    assert sorted(indices) == list(range(N)), \
        "Index mismatch — re-run 01_prepare_data.py to regenerate clean JSONL."

    print(f"\nLoading model: {EMBEDDING_MODEL}")
    print(f"Device: {EMBEDDING_DEVICE}  |  Batch size: {EMBEDDING_BATCH}")
    model = SentenceTransformer(EMBEDDING_MODEL, device=EMBEDDING_DEVICE)

    print(f"\nEncoding {N:,} texts ...")
    embeddings = model.encode(
        texts,
        batch_size=EMBEDDING_BATCH,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,   # L2-normalise → cosine similarity = dot product
        device=EMBEDDING_DEVICE,
    )

    # embeddings shape: (N, EMBEDDING_DIM)
    assert embeddings.shape == (N, EMBEDDING_DIM), \
        f"Unexpected shape: {embeddings.shape}"

    # Save as float32 (halves memory vs float64, no meaningful precision loss)
    embeddings = embeddings.astype(np.float32)

    print(f"\nSaving embeddings to {EMBEDDINGS_NPY} ...")
    np.save(EMBEDDINGS_NPY, embeddings)

    # Quick sanity check: verify a few dot products are <= 1.0 (unit vectors)
    sample_norms = np.linalg.norm(embeddings[:10], axis=1)
    print(f"\nSanity check — first 10 vector norms (should all be ~1.0):")
    print(f"  {sample_norms.round(4)}")

    size_mb = EMBEDDINGS_NPY.stat().st_size / 1_048_576
    print(f"\nDone. Embeddings saved: {size_mb:.1f} MB  "
          f"(shape: {embeddings.shape}, dtype: {embeddings.dtype})")


if __name__ == "__main__":
    main()
