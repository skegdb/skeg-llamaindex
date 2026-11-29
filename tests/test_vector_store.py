"""SkegVectorStore integration tests.

The tests need llama-index-core installed; if it is not, the file
skips automatically. We don't list llama-index-core in install_requires
of the adapter so users can still install the module for type checking.
"""

from __future__ import annotations

import contextlib
import random
import struct

import pytest
from skeg.errors import ServerError

llama_index = pytest.importorskip("llama_index.core")

# These imports run only when llama-index-core is installed; the
# importorskip above gates them. ruff E402 is silenced for this
# canonical pytest pattern.
from llama_index.core.schema import TextNode  # noqa: E402
from llama_index.core.vector_stores.types import VectorStoreQuery  # noqa: E402
from llama_index.core.vector_stores.types import (  # noqa: E402
    FilterCondition,
    FilterOperator,
    MetadataFilter,
    MetadataFilters,
)
from skeg_llamaindex import SkegVectorStore  # noqa: E402
from skeg_llamaindex.vector_store import (  # noqa: E402
    _node_id_to_vec_id,
    _serialize_blob,
)


def _vec(dim: int, seed: int) -> list[float]:
    rng = random.Random(seed)
    v = [rng.gauss(0.0, 1.0) for _ in range(dim)]
    norm = sum(x * x for x in v) ** 0.5
    return [x / norm for x in v] if norm > 0 else v


@pytest.fixture
def store(resp_server: dict, request: pytest.FixtureRequest) -> SkegVectorStore:
    # Per-test VINDEX name avoids cross-test interference.
    index = f"notes-{request.node.name}"
    uri = f"skeg://{resp_server['host']}:{resp_server['port']}/{index}"
    store = SkegVectorStore.from_uri(uri, dim=8, kind="f32", backend="flat")
    yield store
    try:
        store.client.vindex_drop(index)
    except Exception:
        pass
    store.client.close()


def test_add_then_query_finds_node(store: SkegVectorStore) -> None:
    nodes = []
    for i in range(5):
        n = TextNode(text=f"text-{i}", embedding=_vec(8, seed=i + 100))
        nodes.append(n)
    stored = store.add(nodes)
    assert len(stored) == 5

    # Query with the embedding of node 0; node 0 must be the top hit.
    q = VectorStoreQuery(
        query_embedding=nodes[0].embedding,
        similarity_top_k=3,
    )
    result = store.query(q)
    assert nodes[0].node_id in result.ids
    assert result.ids[0] == nodes[0].node_id  # closest first


def test_default_creates_a_durable_index(resp_server: dict) -> None:
    addr = f"skeg://{resp_server['host']}:{resp_server['port']}"
    with SkegVectorStore.from_uri(addr + "/llama-default-disk", dim=8) as store:
        entry = next(
            row for row in store.client.vindex_list() if row["name"] == store.index_name
        )
        assert entry["backend"] == "disk"


def test_reused_node_id_stays_local_to_its_index(resp_server: dict) -> None:
    addr = f"skeg://{resp_server['host']}:{resp_server['port']}"
    vector = _vec(8, seed=300)
    with (
        SkegVectorStore.from_uri(addr + "/llama-first", dim=8, backend="disk") as first,
        SkegVectorStore.from_uri(
            addr + "/llama-second", dim=8, backend="disk"
        ) as second,
    ):
        first.add([TextNode(id_="shared", text="first", embedding=vector)])
        second.add([TextNode(id_="shared", text="second", embedding=vector)])
        query = VectorStoreQuery(query_embedding=vector, similarity_top_k=1)
        assert first.query(query).nodes[0].text == "first"
        assert second.get_nodes(["shared"])[0].text == "second"
        second.delete("shared")
        assert first.lookup_text("shared") == ("first", {})
        assert second.lookup_text("shared") is None


def test_legacy_records_require_a_read_only_opt_in(resp_server: dict) -> None:
    uri = f"skeg://{resp_server['host']}:{resp_server['port']}/llama-legacy"
    vector = _vec(8, seed=84)
    node = TextNode(id_="old", text="legacy text", embedding=vector)
    query = VectorStoreQuery(query_embedding=vector, similarity_top_k=1)
    with SkegVectorStore.from_uri(uri, dim=8, backend="disk") as store:
        vec_id = _node_id_to_vec_id(node.node_id)
        store.client.vset(store.index_name, vec_id, vector)
        store.client.set(b"nid:" + struct.pack("<Q", vec_id), b"old")
        store.client.set(b"meta:old", _serialize_blob(node.text, {}))
        assert store.query(query).ids == []
    with SkegVectorStore.from_uri(uri, dim=8, create=False, legacy_keys=True) as store:
        assert store.query(query).nodes[0].text == "legacy text"
        with pytest.raises(ValueError, match="read-only"):
            store.delete(node.node_id)


def test_filter_selects_eligible_nodes_before_top_k(resp_server: dict) -> None:
    addr = f"skeg://{resp_server['host']}:{resp_server['port']}"
    vector = [1.0, 0.0] + [0.0] * 6
    other = [0.0, 1.0] + [0.0] * 6
    with SkegVectorStore.from_uri(
        addr + "/llama-filter", dim=8, backend="disk"
    ) as store:
        store.add(
            [
                TextNode(
                    id_="closest",
                    text="closest",
                    embedding=vector,
                    metadata={"topic": "billing", "year": 2025},
                ),
                TextNode(
                    id_="eligible",
                    text="eligible",
                    embedding=other,
                    metadata={"topic": "account recovery", "year": 2025},
                ),
                TextNode(
                    id_="string-year",
                    text="string",
                    embedding=vector,
                    metadata={"topic": "account recovery", "year": "2025"},
                ),
            ]
        )
        filters = MetadataFilters(
            filters=[
                MetadataFilters(
                    condition=FilterCondition.OR,
                    filters=[
                        MetadataFilter(key="topic", value="account recovery"),
                        MetadataFilter(key="topic", value="support"),
                    ],
                ),
                MetadataFilter(key="year", value=2025),
            ]
        )
        result = store.query(
            VectorStoreQuery(
                query_embedding=vector, similarity_top_k=1, filters=filters
            )
        )
        assert result.ids == ["eligible"]


def test_unsupported_filter_is_rejected(resp_server: dict) -> None:
    addr = f"skeg://{resp_server['host']}:{resp_server['port']}"
    with SkegVectorStore.from_uri(
        addr + "/llama-unsupported", dim=8, backend="disk"
    ) as store:
        query = VectorStoreQuery(
            query_embedding=_vec(8, seed=34),
            filters=MetadataFilters(
                filters=[
                    MetadataFilter(key="year", value=2025, operator=FilterOperator.GT),
                ]
            ),
        )
        with pytest.raises(ValueError, match="filter operator"):
            store.query(query)


def test_replacing_node_without_metadata_removes_filter_fields(
    resp_server: dict,
) -> None:
    uri = f"skeg://{resp_server['host']}:{resp_server['port']}/llama-clear-filter"
    vector = _vec(8, seed=55)
    query = VectorStoreQuery(
        query_embedding=vector,
        filters=MetadataFilters(filters=[MetadataFilter(key="topic", value="billing")]),
    )
    with SkegVectorStore.from_uri(uri, dim=8) as store:
        store.add(
            [
                TextNode(
                    id_="one",
                    text="old",
                    embedding=vector,
                    metadata={"topic": "billing"},
                )
            ]
        )
        assert store.query(query).ids == ["one"]
        store.add([TextNode(id_="one", text="new", embedding=vector)])
        assert store.query(query).ids == []
        assert store.lookup_text("one") == ("new", {})


def test_add_rejects_dim_mismatch(store: SkegVectorStore) -> None:
    n = TextNode(text="wrong-dim", embedding=[0.0] * 16)  # store dim is 8
    with pytest.raises(ValueError, match="dim"):
        store.add([n])


def test_lookup_text_returns_text_and_metadata(store: SkegVectorStore) -> None:
    n = TextNode(
        text="hello world",
        embedding=_vec(8, seed=42),
        metadata={"source": "test"},
    )
    store.add([n])
    out = store.lookup_text(n.node_id)
    assert out is not None
    text, meta = out
    assert text == "hello world"
    assert meta.get("source") == "test"


def test_delete_removes_node(store: SkegVectorStore) -> None:
    n = TextNode(text="to-delete", embedding=_vec(8, seed=99))
    store.add([n])
    store.delete(n.node_id)
    # After delete, lookup_text should return None and a query for the
    # node's exact embedding should not list it.
    assert store.lookup_text(n.node_id) is None
    q = VectorStoreQuery(query_embedding=n.embedding, similarity_top_k=1)
    result = store.query(q)
    assert n.node_id not in result.ids


@pytest.mark.parametrize("kind", ["tq1", "tq2", "tq4"])
def test_turboquant_tiers_round_trip(resp_server: dict, kind: str) -> None:
    """The TurboQuant tiers are the reason the store speaks RESP3.

    They are unreachable over native v1 - kind byte 3 means PQ there - so a
    store pinned to the binary protocol could never offer them.
    """
    index = f"notes-tq-{kind}"
    uri = f"skeg://{resp_server['host']}:{resp_server['port']}/{index}"
    store = SkegVectorStore.from_uri(uri, dim=8, kind=kind, backend="disk")
    try:
        nodes = [
            TextNode(text=f"text-{i}", embedding=_vec(8, seed=i + 700))
            for i in range(5)
        ]
        store.add(nodes)
        result = store.query(
            VectorStoreQuery(query_embedding=nodes[0].embedding, similarity_top_k=3)
        )
        assert result.ids, f"{kind}: query returned nothing"
        assert nodes[0].node_id in result.ids, f"{kind}: exact match not in top-3"
    finally:
        # The index is gone if creation failed; that is not a test failure.
        with contextlib.suppress(ServerError):
            store.client.vindex_drop(index)
        store.client.close()


def test_default_kind_is_tq2(resp_server: dict) -> None:
    """Omitting `kind` takes the server's default tier rather than int8."""
    index = "notes-default-kind"
    uri = f"skeg://{resp_server['host']}:{resp_server['port']}/{index}"
    store = SkegVectorStore.from_uri(uri, dim=8, backend="flat")
    try:
        row = next(r for r in store.client.vindex_list() if r["name"] == index)
        assert row["kind"] == "tq2"
    finally:
        # The index is gone if creation failed; that is not a test failure.
        with contextlib.suppress(ServerError):
            store.client.vindex_drop(index)
        store.client.close()
