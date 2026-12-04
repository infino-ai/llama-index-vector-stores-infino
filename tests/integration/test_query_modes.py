from __future__ import annotations

import pytest
from llama_index.core.vector_stores.types import (
    MetadataFilter,
    MetadataFilters,
    VectorStoreQuery,
    VectorStoreQueryMode,
)

from tests.integration.conftest import vec


def _query(**kwargs) -> VectorStoreQuery:
    kwargs.setdefault("similarity_top_k", 3)
    return VectorStoreQuery(**kwargs)


def test_default_mode_returns_vector_neighbours(store, seeded_nodes):
    store.add(seeded_nodes)
    result = store.query(_query(query_embedding=vec(0.10)))
    assert len(result.nodes) == 3
    assert result.ids[0] == "n1"
    assert all(s is not None for s in result.similarities)


def test_text_search_mode_runs_bm25(store, seeded_nodes):
    store.add(seeded_nodes)
    result = store.query(_query(query_str="billing", mode=VectorStoreQueryMode.TEXT_SEARCH))
    assert {n.node_id for n in result.nodes} == {"n2", "n4"}


def test_hybrid_mode_returns_rrf_results(store, seeded_nodes):
    store.add(seeded_nodes)
    result = store.query(
        _query(
            query_str="billing",
            query_embedding=vec(0.30),
            mode=VectorStoreQueryMode.HYBRID,
        )
    )
    assert len(result.nodes) >= 1
    assert result.similarities is not None
    # RRF scores decrease monotonically by rank.
    sims = result.similarities
    assert all(sims[i] >= sims[i + 1] for i in range(len(sims) - 1))


def test_mmr_requires_embed_model(store, seeded_nodes):
    store.add(seeded_nodes)
    with pytest.raises(ValueError, match="embed_model"):
        store.query(_query(query_embedding=vec(0.10), mode=VectorStoreQueryMode.MMR))


def test_mmr_diversifies_results(store, seeded_nodes, embed_model):
    store.add(seeded_nodes)
    result = store.query(
        _query(
            query_embedding=embed_model._signature("vector search"),
            mode=VectorStoreQueryMode.MMR,
            mmr_threshold=0.5,
        ),
        embed_model=embed_model,
    )
    assert len(result.nodes) == 3
    assert len({n.node_id for n in result.nodes}) == 3


def test_filter_query_pushdown_prunes_before_ranking(store, seeded_nodes):
    store.add(seeded_nodes)
    result = store.query(_query(query_embedding=vec(0.10)), filter_query="billing")
    assert {n.node_id for n in result.nodes} <= {"n2", "n4"}


def test_structured_filter_post_rank(store, seeded_nodes):
    store.add(seeded_nodes)
    result = store.query(
        _query(
            query_embedding=vec(0.10),
            filters=MetadataFilters(filters=[MetadataFilter(key="category", value="support")]),
        )
    )
    assert {n.node_id for n in result.nodes} <= {"n2", "n4"}


def test_structured_and_pushdown_are_mutually_exclusive(store, seeded_nodes):
    store.add(seeded_nodes)
    with pytest.raises(ValueError, match="cannot be combined"):
        store.query(
            _query(
                query_embedding=vec(0.10),
                filters=MetadataFilters(filters=[MetadataFilter(key="category", value="tech")]),
            ),
            filter_query="billing",
        )


def test_search_by_sql_returns_nodes(store, seeded_nodes):
    store.add(seeded_nodes)
    columns = "node_id, ref_doc_id, text, category, year, _node_content, _node_type"
    result = store.search_by_sql(f"SELECT {columns} FROM docs WHERE category = 'tech'")
    assert {n.node_id for n in result.nodes} == {"n1", "n3"}


def test_unsupported_mode_raises(store, seeded_nodes):
    store.add(seeded_nodes)
    with pytest.raises(NotImplementedError):
        store.query(_query(query_embedding=vec(0.10), mode=VectorStoreQueryMode.SPARSE))


def test_empty_table_returns_empty_results(store):
    result = store.query(_query(query_embedding=vec(0.10)))
    assert result.nodes == []
    assert result.ids == []


def test_text_search_applies_structured_filter(store, seeded_nodes):
    store.add(seeded_nodes)
    result = store.query(
        _query(
            query_str="billing",
            mode=VectorStoreQueryMode.TEXT_SEARCH,
            filters=MetadataFilters(filters=[MetadataFilter(key="year", value=2024)]),
        )
    )
    assert {n.node_id for n in result.nodes} == {"n4"}


def test_hybrid_applies_structured_filter(store, seeded_nodes):
    store.add(seeded_nodes)
    result = store.query(
        _query(
            query_str="billing",
            query_embedding=vec(0.30),
            mode=VectorStoreQueryMode.HYBRID,
            filters=MetadataFilters(filters=[MetadataFilter(key="category", value="tech")]),
        )
    )
    # Exactly the tech rows: pins the filter, not just the ranking.
    assert {n.node_id for n in result.nodes} == {"n1", "n3"}


@pytest.mark.parametrize("mode", [VectorStoreQueryMode.TEXT_SEARCH, VectorStoreQueryMode.HYBRID])
def test_filter_query_rejected_outside_vector_search(store, seeded_nodes, mode):
    store.add(seeded_nodes)
    with pytest.raises(ValueError, match="filter_query"):
        store.query(
            _query(query_str="billing", query_embedding=vec(0.30), mode=mode),
            filter_query="billing",
        )


def test_mmr_applies_structured_filter(store, seeded_nodes, embed_model):
    store.add(seeded_nodes)
    result = store.query(
        _query(
            query_embedding=vec(0.10),
            mode=VectorStoreQueryMode.MMR,
            filters=MetadataFilters(filters=[MetadataFilter(key="category", value="tech")]),
        ),
        embed_model=embed_model,
    )
    assert {n.node_id for n in result.nodes} == {"n1", "n3"}


def test_mmr_applies_filter_query_pushdown(store, seeded_nodes, embed_model):
    store.add(seeded_nodes)
    result = store.query(
        _query(query_embedding=vec(0.10), mode=VectorStoreQueryMode.MMR),
        embed_model=embed_model,
        filter_query="billing",
    )
    assert {n.node_id for n in result.nodes} == {"n2", "n4"}


@pytest.fixture
def many_nodes():
    """600 rows where `category` "rare" holds 12 — too few for a 10x pool."""
    from tests.integration.conftest import make_node

    nodes = []
    for i in range(600):
        category = "rare" if i % 50 == 0 else "common"
        nodes.append(
            make_node(
                f"row {i} lorem ipsum",
                id_=f"m{i}",
                embedding=vec(i / 600),
                metadata={"category": category, "year": 2000 + (i % 10)},
            )
        )
    return nodes


RANKED_MODES = [
    VectorStoreQueryMode.DEFAULT,
    VectorStoreQueryMode.TEXT_SEARCH,
    VectorStoreQueryMode.HYBRID,
]


def _filtered(mode, category, top_k):
    return _query(
        query_str="lorem",
        query_embedding=vec(0.99),
        mode=mode,
        similarity_top_k=top_k,
        filters=MetadataFilters(filters=[MetadataFilter(key="category", value=category)]),
    )


@pytest.mark.parametrize("mode", RANKED_MODES)
def test_selective_filter_still_fills_top_k(store, many_nodes, mode):
    store.add(many_nodes)
    result = store.query(_filtered(mode, "rare", 10))
    assert len(result.nodes) == 10
    assert all(n.metadata["category"] == "rare" for n in result.nodes)


@pytest.mark.parametrize("mode", RANKED_MODES)
def test_filter_matching_fewer_than_k_returns_all_matches(store, many_nodes, mode):
    store.add(many_nodes)
    assert len(store.query(_filtered(mode, "rare", 20)).nodes) == 12


@pytest.mark.parametrize("mode", RANKED_MODES)
def test_filter_matching_nothing_returns_empty(store, many_nodes, mode):
    store.add(many_nodes)
    assert store.query(_filtered(mode, "absent", 10)).nodes == []


@pytest.mark.parametrize("mode", RANKED_MODES)
def test_doc_ids_and_node_ids_constrain_the_search(store, seeded_nodes, mode):
    store.add(seeded_nodes)
    by_doc = _query(query_str="billing", query_embedding=vec(0.1), mode=mode, doc_ids=["doc-b"])
    by_node = _query(query_str="billing", query_embedding=vec(0.1), mode=mode, node_ids=["n2"])
    assert {n.node_id for n in store.query(by_doc).nodes} == {"n2", "n4"}
    assert [n.node_id for n in store.query(by_node).nodes] == ["n2"]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("alpha", 0.5),
        ("sparse_top_k", 5),
        ("output_fields", ["text"]),
        ("embedding_field", "other"),
    ],
)
def test_unsupported_query_fields_raise(store, field, value):
    with pytest.raises(ValueError, match=field):
        store.query(_query(query_embedding=vec(0.1), **{field: value}))


def test_empty_node_ids_in_a_query_are_unconstrained(store, seeded_nodes):
    store.add(seeded_nodes)
    assert len(store.query(_query(query_embedding=vec(0.1), node_ids=[])).nodes) == 3


@pytest.mark.parametrize("mode", [VectorStoreQueryMode.TEXT_SEARCH, VectorStoreQueryMode.HYBRID])
@pytest.mark.parametrize(
    "query_str", ['"billing" dispute', "+billing -question", 'unbalanced "billing', "- billing +"]
)
def test_query_str_is_searched_as_plain_words(store, seeded_nodes, mode, query_str):
    store.add(seeded_nodes)
    result = store.query(_query(query_str=query_str, query_embedding=vec(0.3), mode=mode))
    assert {"n2", "n4"} <= {n.node_id for n in result.nodes}


def test_query_str_of_only_syntax_is_rejected(store):
    with pytest.raises(ValueError, match="query_str is required"):
        store.query(_query(query_str='"" + -', mode=VectorStoreQueryMode.TEXT_SEARCH))
