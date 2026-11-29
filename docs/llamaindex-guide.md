# Use Skeg with LlamaIndex

Use [Skeg](https://github.com/skegdb/skeg) to store and retrieve
LlamaIndex nodes with dense embeddings. `SkegVectorStore` writes vectors
to a Skeg index and stores node text and metadata as key-value records.

## Install

Use Python 3.10 or later and the Skeg 0.8 executable. The adapter accepts
Skeg Python SDK 0.2 and 0.3 and installs `llama-index-core`.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install skeg-llamaindex==0.3.0
```

Download the server from the [Skeg releases](https://github.com/skegdb/skeg/releases).

## Start Skeg

In another terminal, start a server on a fresh store and bind it to
loopback. The exercise uses a local server that allows connections
without a login.

```sh
data_dir=$(mktemp -d "${TMPDIR:-/tmp}/skeg-llamaindex.XXXXXX")
printf 'Example store: %s\n' "$data_dir"
SKEG_SHARDS=1 skeg --data-dir "$data_dir" --addr 127.0.0.1:6379 --protocol resp3
```

If port 6379 is already in use, choose another port and update the
server command and the URI in the example.

## Store and retrieve nodes

The default backend creates a durable disk index. To create an ephemeral
flat index on Skeg 0.8, use `backend="flat"` and install SDK 0.3.

Run this example in the virtual environment. It uses two fixed vectors
to demonstrate retrieval without a model or a model-provider account.
In an application, generate node and query embeddings with the same model
and set `dim` to its output dimension.

```python
from llama_index.core.schema import TextNode
from llama_index.core.vector_stores.types import (
    MetadataFilter,
    MetadataFilters,
    VectorStoreQuery,
)
from skeg_llamaindex import SkegVectorStore

account_vector = [1.0, 0.0] + [0.0] * 6
billing_vector = [0.0, 1.0] + [0.0] * 6

with SkegVectorStore.from_uri(
    "skeg://127.0.0.1:6379/help_articles",
    dim=8,
) as store:
    store.add([
        TextNode(
            id_="reset-password",
            text="Reset your password",
            embedding=account_vector,
            metadata={"topic": "account recovery"},
        ),
        TextNode(
            id_="download-invoice",
            text="Download an invoice",
            embedding=billing_vector,
            metadata={"topic": "billing"},
        ),
    ])
    result = store.query(
        VectorStoreQuery(
            query_embedding=billing_vector,
            similarity_top_k=1,
            filters=MetadataFilters(
                filters=[MetadataFilter(key="topic", value="account recovery")]
            ),
        )
    )
    for node in result.nodes or []:
        print(node.node_id, node.text)
```

Expect `reset-password Reset your password`. The filter selects account
recovery even though the query vector matches billing. The context manager
closes the connection and leaves the nodes in the store. Stop Skeg with
Ctrl+C before removing the exercise directory.

## Use an existing index

Open an index with `create=False` when the adapter should use data
already written. The index must have the same dimension as the
embeddings. Retrieval also needs the adapter's key-value records to
reconstruct node IDs, text and metadata. A store populated only by
`skeg-cli build` contains vectors without those records.

## Upgrade an existing adapter index

Earlier revisions shared text and reverse-ID keys across indexes. Reindex
the original nodes into a fresh index to populate the new keys and enable
filters. Keep the old store until you have verified the new one.

If you need to read records from an earlier revision, open its index with
`create=False, legacy_keys=True`. Use this mode only when you know the old
indexes used distinct node IDs within the KV namespace. This mode allows
unfiltered reads and refuses changes. It cannot recover text that an older
adapter already overwrote.

## Behaviour and limits

- Node IDs are scoped to the index. The adapter stores the full metadata
  alongside the text and indexes string and integer fields for filtering.
  The indexed fields are subject to the server's vector payload limit.
- `VectorStoreQuery.filters` supports equality on strings and integers,
  with nested AND or OR groups. Skeg applies the filter before selecting
  the top-k. The adapter rejects unsupported operators and value types.
- A dense search may return fewer nodes than requested if KV reverse
  mappings are missing. A node write sends the vector and KV records
  separately, so inspect partial writes before retrying.
- The adapter is synchronous. Use separate connections for concurrent
  workers. `delete()` takes the node ID supplied to `add()`.
- `from_uri()` opens a connection without a login. For an authenticated
  server, pass an already authenticated `RespClient` to
  `SkegVectorStore(client=..., index_name=..., dim=...)` and manage its
  lifetime in the caller. This form uses an existing index.

## Tests

Set `SKEG_RESP3_BIN` to a Skeg executable for the live tests. The tests
also cover flat index creation. Use SDK 0.3 to run those cases on Skeg 0.8.

## License

Apache-2.0. See [LICENSE](../LICENSE).
