"""Build a FAISS index and JSON metadata from a CSV article corpus."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "index"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="CSV corpus path")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--model", default="all-MiniLM-L6-v2")
    parser.add_argument("--chunk-size", type=int, default=800)
    parser.add_argument("--chunk-overlap", type=int, default=100)
    return parser.parse_args()


def split_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Split text into deterministic, overlapping character chunks."""
    if chunk_size < 1 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Expected: chunk_size > overlap >= 0")

    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            boundary = text.rfind(" ", start + chunk_size // 2, end)
            if boundary > start:
                end = boundary
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == len(text):
            break
        start = end - overlap
    return chunks


def article_text(row: dict[str, str]) -> str:
    return "\n".join(
        (
            f"TITLE: {row.get('title', '')}",
            f"AUTHORS: {row.get('authors', '')}",
            f"JOURNAL: {row.get('journal', '')}, {row.get('year', '')}",
            f"ABSTRACT: {row.get('abstract', '')}",
            f"KEYWORDS: {row.get('keywords', '')}",
        )
    )


def main() -> None:
    args = parse_args()
    input_path = args.input.resolve()
    output_path = args.output.resolve()

    with input_path.open("r", encoding="utf-8-sig", newline="") as source:
        articles = list(csv.DictReader(source))
    if not articles:
        raise ValueError(f"The corpus is empty: {input_path}")

    texts: list[str] = []
    metadata: list[dict[str, str]] = []
    for article in articles:
        for position, chunk in enumerate(
            split_text(article_text(article), args.chunk_size, args.chunk_overlap)
        ):
            texts.append(chunk)
            metadata.append(
                {
                    "text": chunk,
                    "pmid": article.get("pmid", ""),
                    "pmcid": article.get("pmcid", ""),
                    "title": article.get("title", ""),
                    "year": article.get("year", ""),
                    "journal": article.get("journal", ""),
                    "doi": article.get("doi", ""),
                    "chunk_id": f"{article.get('pmid', 'unknown')}_{position}",
                }
            )

    model = SentenceTransformer(args.model)
    embeddings = model.encode(texts, show_progress_bar=True)
    embeddings = np.asarray(embeddings, dtype="float32")

    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(embeddings)

    output_path.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(output_path / "alzheimer_index.faiss"))
    with (output_path / "metadata.json").open("w", encoding="utf-8") as target:
        json.dump(metadata, target, ensure_ascii=False, indent=2)

    print(
        f"Built {index.ntotal} chunks from {len(articles)} articles "
        f"with dimension {index.d}."
    )


if __name__ == "__main__":
    main()
