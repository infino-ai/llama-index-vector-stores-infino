"""The two agent tools: filtered hybrid search over reviews, and SQL over reviews and products."""

from __future__ import annotations

from typing import Any

from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.vector_stores.types import (
    FilterOperator,
    MetadataFilter,
    MetadataFilters,
    VectorStoreQuery,
    VectorStoreQueryMode,
)

from llama_index.vector_stores.infino import InfinoVectorStore

QUERY_VECTOR = "{query_vector}"
MAX_ROWS = 50
SNIPPET_CHARS = 200


class ShopTools:
    """Search and SQL over Amazon beauty reviews and the products they review."""

    def __init__(self, store: InfinoVectorStore, embed_model: BaseEmbedding) -> None:
        self.store = store
        self.embed_model = embed_model

    def search_reviews(
        self,
        query: str,
        min_rating: int | None = None,
        max_rating: int | None = None,
        year_from: int | None = None,
        store: str | None = None,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """Find the reviews most relevant to `query`, ranked by hybrid (BM25 + vector) search.

        Optional filters narrow the search before ranking: `min_rating` and `max_rating`
        bound the star rating (1 to 5, inclusive); `year_from` keeps reviews written in that
        year or later; `store` keeps one brand or seller, spelled as in the catalog. Returns
        the product, its store, the rating, the year and a snippet.
        """
        filters = [
            MetadataFilter(key=key, value=value, operator=op)
            for key, value, op in [
                ("rating", min_rating, FilterOperator.GTE),
                ("rating", max_rating, FilterOperator.LTE),
                ("year", year_from, FilterOperator.GTE),
                ("store", store, FilterOperator.EQ),
            ]
            if value is not None
        ]
        result = self.store.query(
            VectorStoreQuery(
                query_str=query,
                query_embedding=self.embed_model.get_query_embedding(query),
                similarity_top_k=top_k,
                mode=VectorStoreQueryMode.HYBRID,
                filters=MetadataFilters(filters=filters) if filters else None,
            )
        )
        return [
            {
                "product": node.metadata["product"][:80],
                "store": node.metadata["store"],
                "rating": node.metadata["rating"],
                "year": node.metadata["year"],
                "review": node.get_content()[:SNIPPET_CHARS],
            }
            for node in result.nodes
        ]

    def run_sql(self, sql: str, search_text: str | None = None) -> list[dict[str, Any]]:
        """Run one read-only SQL query (SELECT or WITH) over the review and product tables.

        `reviews`: `text` (review title and body), `parent_asin` (the product), `store`
        (the product's brand or seller), `rating` (1 to 5), `year`, `verified` (verified
        purchase, boolean).
        `products`: `parent_asin` (joins `reviews.parent_asin`), `title`, `store` (the
        brand or seller), `average_rating`, `rating_number` (how many ratings), `price`
        (USD, often null).
        Search functions can be used in FROM and then filtered, joined and grouped like a
        table; each adds a `score` column:
        - hybrid_search('reviews', 'text', '<words>', 'embedding', '{query_vector}', <k>)
          ranks by BM25 and vector search together; higher score is better.
        - bm25_search('reviews', 'text', '<words>', <k>): keyword ranking, higher is better.
        - vector_search('reviews', 'embedding', '{query_vector}', <k>): smaller is nearer.
        A WHERE on the search function's own columns runs inside the search: the k results
        are the top k among rows that pass it. A WHERE on a joined table's columns runs after
        the search, on its k results. Filter `reviews.store` to search within a brand, and
        `products.store` to keep a brand's share of an unfiltered search.
        Write the literal '{query_vector}' and pass the words to embed as `search_text`.
        Returns at most 50 rows; text values are cut to 200 characters.
        """
        if not sql.lstrip().lower().startswith(("select", "with")):
            return [{"error": "only SELECT or WITH queries are allowed"}]
        if QUERY_VECTOR in sql:
            if not search_text:
                return [{"error": "the query uses {query_vector}; pass search_text to embed"}]
            vector = self.embed_model.get_query_embedding(search_text)
            sql = sql.replace(QUERY_VECTOR, ",".join(repr(float(x)) for x in vector))
        try:
            rows = self.store.client.query_sql(sql).slice(0, MAX_ROWS).to_pylist()
        except Exception as error:  # the agent reads the message and fixes its query
            return [{"error": str(error)}]
        return [
            {k: v[:SNIPPET_CHARS] if isinstance(v, str) else v for k, v in row.items()}
            for row in rows
        ]
