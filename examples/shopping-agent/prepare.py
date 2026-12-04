"""Load Amazon beauty reviews and their products into two Infino tables.

Run once: `python prepare.py`. Downloads the All Beauty category of Amazon Reviews 2023
(about 540 MB), samples 100,000 reviews, embeds them, and writes `reviews` (a LlamaIndex
vector store) and `products` to `INFINO_URI` (default `./shop-infino`).
"""

from __future__ import annotations

import json
import os
import random
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import infino
import pyarrow as pa
from dotenv import load_dotenv
from llama_index.core.schema import TextNode
from sentence_transformers import SentenceTransformer

from llama_index.vector_stores.infino import InfinoVectorStore

SOURCE = "https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main/raw"
REVIEWS_FILE = "review_categories/All_Beauty.jsonl"
PRODUCTS_FILE = "meta_categories/meta_All_Beauty.jsonl"
CACHE = Path(__file__).resolve().parent / ".cache"
SAMPLE_SIZE = 100_000
MIN_REVIEW_CHARS = 40
SEED = 7
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DIM = 384
REVIEW_COLUMNS = [
    pa.field("parent_asin", pa.large_utf8(), nullable=False),
    pa.field("rating", pa.int64(), nullable=False),
    pa.field("year", pa.int64(), nullable=False),
    pa.field("verified", pa.bool_(), nullable=False),
    pa.field("store", pa.large_utf8(), nullable=True),
]
PRODUCT_SCHEMA = pa.schema(
    [
        pa.field("parent_asin", pa.large_utf8(), nullable=False),
        pa.field("title", pa.large_utf8(), nullable=False),
        pa.field("store", pa.large_utf8(), nullable=True),
        pa.field("average_rating", pa.float64(), nullable=True),
        pa.field("rating_number", pa.int64(), nullable=True),
        pa.field("price", pa.float64(), nullable=True),
    ]
)


def download(name: str) -> Path:
    path = CACHE / Path(name).name
    if not path.exists():
        print(f"downloading {path.name}...")
        urllib.request.urlretrieve(f"{SOURCE}/{name}", path)
    return path


def sample_reviews(path: Path) -> list[dict]:
    """A fixed-seed uniform sample of reviews long enough to say something."""
    rng = random.Random(SEED)
    chosen: list[dict] = []
    seen = 0
    with path.open() as f:
        for line in f:
            r = json.loads(line)
            text = " ".join(f"{r['title']}. {r['text']}".split())
            if len(r["text"]) < MIN_REVIEW_CHARS:
                continue
            review = {
                "id": f"{r['user_id']}:{r['asin']}:{r['timestamp']}",
                "parent_asin": r["parent_asin"],
                "text": text,
                "rating": int(r["rating"]),
                "year": datetime.fromtimestamp(r["timestamp"] / 1000, timezone.utc).year,
                "verified": bool(r["verified_purchase"]),
            }
            if len(chosen) < SAMPLE_SIZE:
                chosen.append(review)
            elif (j := rng.randrange(seen + 1)) < SAMPLE_SIZE:
                chosen[j] = review
            seen += 1
    return chosen


def products_for(path: Path, asins: set[str]) -> list[dict]:
    rows = []
    with path.open() as f:
        for line in f:
            p = json.loads(line)
            if p["parent_asin"] in asins and p.get("title"):
                price = p.get("price")
                rows.append(
                    {
                        "parent_asin": p["parent_asin"],
                        "title": " ".join(p["title"].split()),
                        "store": p.get("store") or None,
                        "average_rating": p.get("average_rating"),
                        "rating_number": p.get("rating_number"),
                        "price": float(price) if isinstance(price, (int, float)) else None,
                    }
                )
    return rows


def main() -> None:
    load_dotenv()
    CACHE.mkdir(exist_ok=True)
    reviews = sample_reviews(download(REVIEWS_FILE))
    products = products_for(download(PRODUCTS_FILE), {r["parent_asin"] for r in reviews})
    known = {p["parent_asin"]: p for p in products}
    unique = {r["id"]: r for r in reviews if r["parent_asin"] in known}
    reviews = list(unique.values())

    vectors = SentenceTransformer(EMBED_MODEL).encode(
        [r["text"] for r in reviews],
        batch_size=256,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    uri = os.environ.get("INFINO_URI", "./shop-infino")
    hosted = uri.startswith("https://")
    connection = (
        infino.connect(uri, api_key=os.environ["INFINO_API_KEY"]) if hosted else infino.connect(uri)
    )
    for name in ("reviews", "products"):
        if name in connection.list_tables():
            raise SystemExit(f"table {name!r} already exists at {uri}; drop it first to reload")

    store = InfinoVectorStore(connection, "reviews", dim=DIM, metadata_columns=REVIEW_COLUMNS)
    nodes = [
        TextNode(
            id_=r["id"],
            text=r["text"],
            embedding=vector.tolist(),
            metadata={
                "parent_asin": r["parent_asin"],
                "rating": r["rating"],
                "year": r["year"],
                "verified": r["verified"],
                "product": known[r["parent_asin"]]["title"],
                "store": known[r["parent_asin"]]["store"],
            },
        )
        for r, vector in zip(reviews, vectors, strict=True)
    ]
    for i in range(0, len(nodes), 5_000):
        store.add(nodes[i : i + 5_000])

    table = connection.create_table("products", PRODUCT_SCHEMA, infino.IndexSpec().fts("title"))
    table.append(pa.Table.from_pylist(products, schema=PRODUCT_SCHEMA))

    if not hosted:
        # Infino Cloud compacts on its own; a local or bucket table is compacted here.
        store.optimize()
    print(f"loaded {store.count():,} reviews of {len(products):,} products")


if __name__ == "__main__":
    main()
