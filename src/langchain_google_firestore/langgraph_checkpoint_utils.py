# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Helpers of `FirestoreCheckpointSaver`: document layout, sizes and deletions."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from typing import Any, Dict, List, NamedTuple, Optional, Set, Tuple, cast
from urllib.parse import quote

from google.api_core.exceptions import AlreadyExists
from google.cloud import firestore  # type: ignore
from google.cloud.firestore_v1.base_query import FieldFilter  # type: ignore
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
    PendingWrite,
    SerializerProtocol,
)
from langgraph.checkpoint.serde import types as serde_types

NAMESPACES_COLLECTION = "langgraph_namespaces"
CHECKPOINTS_COLLECTION = "langgraph_checkpoints"
WRITES_COLLECTION = "langgraph_writes"
CHUNKS_COLLECTION = "langgraph_chunks"

WRITE_BATCH_SIZE = 500
LIST_PAGE_SIZE = 20
FILTER_SCAN_PAGE_SIZE = 100
PRUNE_STRATEGIES = ("keep_latest", "delete")

# Firestore rejects documents over 1 MiB and API requests over 10 MiB. A value
# is stored inline while its whole document, as `_document_bytes` counts it,
# stays within _MAX_INLINE_BYTES; a larger value is split into chunks of
# _CHUNK_BYTES. The distance to Firestore's limits covers what the count
# leaves out: the database part of a document name and the request framing.
_MAX_INLINE_BYTES = 900_000
_CHUNK_BYTES = 900_000
_MAX_BATCH_BYTES = 8_000_000
_MAX_ENCODED_DOC_ID_BYTES = 1000

_METADATA_FIELDS = ["checkpoint_id", "metadata_type", "metadata_data"]
_LINEAGE_FIELDS = ["thread_id", "parent_checkpoint_id", *_METADATA_FIELDS]
_ID_FIELDS = ["checkpoint_id"]
_DOCUMENT_ID_FIELD = "__name__"
# Firestore accepts at most this many values in one `in` filter.
_MAX_IN_VALUES = 30

# A DeltaChannel stores its full value only every so often. In between, a
# checkpoint records how far it is from the last full value in its metadata,
# and LangGraph rebuilds the value from the checkpoints before it.
_DELTA_COUNTERS_KEY = "counters_since_delta_snapshot"
# The type of a full DeltaChannel value. Releases of langgraph-checkpoint that
# predate DeltaChannel do not have it.
_DeltaSnapshot: Any = getattr(serde_types, "_DeltaSnapshot", None)

# How a commit fails when one of its `create` writes finds its document already
# stored. Firestore answers ALREADY_EXISTS. Against a real database the gRPC
# call has also been seen to end as RESOURCE_EXHAUSTED while its status details
# still said ALREADY_EXISTS; google-api-core raises ValueError for that
# mismatch. A ValueError can have other causes, so `put_writes` does not take
# it at its word: it reads which of its documents exist, and raises the error
# again unless one of them has appeared.
_CREATE_REJECTED = (AlreadyExists, ValueError)

# What the names of the chunk documents of a checkpoint's own payload start
# with. Those of a pending write start with the ID of its write document.
_CHECKPOINT_CHUNKS = "cp"

# (kind, document reference, document data); kind is "set", "create", "update"
# or "delete".
_Op = Tuple[str, Any, Optional[Dict[str, Any]]]
# (write once, write reference, write document, [(chunk reference, chunk document)])
_WriteEntry = Tuple[bool, Any, Dict[str, Any], List[Tuple[Any, Dict[str, Any]]]]


def _encode_doc_id(raw: str) -> str:
    """Encode an arbitrary string into a valid, non-reserved Firestore doc ID."""
    encoded = "id_" + quote(raw, safe="")
    if len(encoded.encode("utf-8")) > _MAX_ENCODED_DOC_ID_BYTES:
        return "sha256_" + hashlib.sha256(raw.encode("utf-8")).hexdigest()
    return encoded


def _encode_write_id(task_id: str, idx: int) -> str:
    """Build a collision-free Firestore doc ID for a (task_id, idx) write."""
    return _encode_doc_id(f"{quote(task_id, safe='')}:{idx}")


def _chunk_refs(cp_ref: Any, owner: str, sha256: str, count: int) -> List[Any]:
    """References of the chunk documents that hold one value.

    `owner` is `_CHECKPOINT_CHUNKS` for the payload of the checkpoint itself,
    or the ID of a pending write's document for the value of that write.
    """
    chunks = cp_ref.collection(CHUNKS_COLLECTION)
    return [chunks.document(f"{owner}_{sha256}_{index:06d}") for index in range(count)]


def _chunk_docs(
    cp_ref: Any, owner: str, data: bytes
) -> Tuple[str, List[Tuple[Any, Dict[str, Any]]]]:
    """Split a serialized value into chunk documents that each fit the limit.

    Returns the SHA-256 of the value and the (reference, document) pairs. The
    hash is part of every chunk's name. Two writers that store different
    values for the same owner therefore never write the same chunk document,
    and two that store the same value write the same bytes: the chunks that
    a checkpoint or write document names are always those of one value.
    """
    sha256 = hashlib.sha256(data).hexdigest()
    pieces = [data[i : i + _CHUNK_BYTES] for i in range(0, len(data), _CHUNK_BYTES)]
    refs = _chunk_refs(cp_ref, owner, sha256, len(pieces))
    return sha256, [(ref, {"data": piece}) for ref, piece in zip(refs, pieces)]


def _stored_chunk_refs(cp_ref: Any, owner: str, data: Dict[str, Any]) -> List[Any]:
    """References of the chunks that a checkpoint or write document names.

    The list is empty when the document holds its value itself.
    """
    count = data.get("chunk_count", 0)
    if not count:
        return []
    return _chunk_refs(cp_ref, owner, data["chunk_sha256"], count)


def _join_chunks(refs: Sequence[Any], chunk_data: Dict[str, bytes], what: str) -> bytes:
    """Reassemble a chunked value, failing loudly if any piece is missing."""
    parts: List[bytes] = []
    for ref in refs:
        if ref.id not in chunk_data:
            raise RuntimeError(
                f"{what} is incomplete: chunk document '{ref.id}' is missing. "
                "The value was only partially written or partially deleted."
            )
        parts.append(chunk_data[ref.id])
    return b"".join(parts)


def _value_bytes(value: Any) -> int:
    """Size of a field value the way Firestore counts it."""
    if isinstance(value, bytes):
        return len(value)
    if isinstance(value, str):
        return len(value.encode("utf-8")) + 1
    if isinstance(value, dict):
        return sum(
            len(name.encode("utf-8")) + 1 + _value_bytes(item)
            for name, item in value.items()
        )
    if isinstance(value, Sequence):
        # A list, or a vector, which is a sequence of numbers.
        return sum(_value_bytes(item) for item in value)
    return 8


def _document_bytes(ref: Any, data: Optional[Dict[str, Any]]) -> int:
    """Size of a document the way Firestore counts it.

    That is its name, its field names and its values: strings in UTF-8 bytes,
    maps and lists by what they hold. A delete has no data and counts as the
    name alone.
    """
    return len(ref.path.encode("utf-8")) + 49 + _value_bytes(data or {})


def _apply_ops(batch: Any, ops: Sequence[_Op]) -> None:
    for kind, ref, data in ops:
        if kind == "delete":
            batch.delete(ref)
        elif kind == "create":
            batch.create(ref, data)
        elif kind == "update":
            batch.update(ref, data)
        else:
            batch.set(ref, data)


def _pending_write_ops(entries: Sequence[_WriteEntry], stored: Set[str]) -> List[_Op]:
    """Build the writes that store pending writes, except those in `stored`.

    A regular write is created, so its commit is rejected when another writer
    stored it first. Its chunks are set: they are named after the value, so a
    chunk that is already there holds the same bytes.
    """
    ops: List[_Op] = []
    for write_once, write_ref, document, chunk_docs in entries:
        if write_once and write_ref.id in stored:
            continue
        ops.extend(("set", chunk_ref, chunk) for chunk_ref, chunk in chunk_docs)
        ops.append(("create" if write_once else "set", write_ref, document))
    return ops


def _write_once_refs(entries: Sequence[_WriteEntry]) -> Tuple[List[Any], bool]:
    """References of the regular writes, and whether any of them has chunks."""
    refs = [write_ref for write_once, write_ref, _, _ in entries if write_once]
    chunked = any(write_once and chunk_docs for write_once, _, _, chunk_docs in entries)
    return refs, chunked


def _grpc_transport(client: Any) -> Any:
    """The gRPC transport of a Firestore client, or None before its first call.

    Closing the transport is what closes the channel: the `close` method of a
    Firestore client only closes an HTTP session that it never opens.
    """
    return getattr(client, "_transport", None)


def _keys_only(collection: Any) -> Any:
    """Query the documents of a collection without fetching their fields.

    Listing documents can return their contents, and a page of chunk documents
    is larger than some clients accept in one response.
    """
    return collection.select([_DOCUMENT_ID_FIELD])


class _BatchWriter:
    """Commits buffered writes in order, in batches that fit the API limits."""

    def __init__(self, client: Any) -> None:
        self._client = client
        self._ops: List[_Op] = []
        self._bytes = 0

    def add(self, kind: str, ref: Any, data: Optional[Dict[str, Any]] = None) -> None:
        size = _document_bytes(ref, data)
        if self._ops and (
            len(self._ops) >= WRITE_BATCH_SIZE or self._bytes + size > _MAX_BATCH_BYTES
        ):
            self.flush()
        self._ops.append((kind, ref, data))
        self._bytes += size

    def flush(self) -> None:
        if not self._ops:
            return
        batch = self._client.batch()
        _apply_ops(batch, self._ops)
        self._ops = []
        self._bytes = 0
        batch.commit()


class _AsyncBatchWriter:
    """Async counterpart of `_BatchWriter`."""

    def __init__(self, client: Any) -> None:
        self._client = client
        self._ops: List[_Op] = []
        self._bytes = 0

    async def add(
        self, kind: str, ref: Any, data: Optional[Dict[str, Any]] = None
    ) -> None:
        size = _document_bytes(ref, data)
        if self._ops and (
            len(self._ops) >= WRITE_BATCH_SIZE or self._bytes + size > _MAX_BATCH_BYTES
        ):
            await self.flush()
        self._ops.append((kind, ref, data))
        self._bytes += size

    async def flush(self) -> None:
        if not self._ops:
            return
        batch = self._client.batch()
        _apply_ops(batch, self._ops)
        self._ops = []
        self._bytes = 0
        await batch.commit()


def _matches_metadata_filter(
    metadata: CheckpointMetadata,
    filter_criteria: Optional[Dict[str, Any]],
) -> bool:
    """Return True if metadata satisfies every exact-match filter criterion."""
    if not filter_criteria:
        return True
    return all(
        cast(Dict[str, Any], metadata).get(key) == value
        for key, value in filter_criteria.items()
    )


# (checkpoint snapshot, its metadata)
_Match = Tuple[Any, CheckpointMetadata]


def _accepted(
    serde: SerializerProtocol,
    page: Sequence[Any],
    before_id: Optional[str],
    filter_criteria: Optional[Dict[str, Any]],
) -> List[_Match]:
    """The checkpoints of a listed page that pass the filters, with metadata."""
    matches: List[_Match] = []
    for snapshot in page:
        data = snapshot.to_dict() or {}
        if before_id is not None and data["checkpoint_id"] >= before_id:
            continue
        metadata: CheckpointMetadata = serde.loads_typed(
            (data["metadata_type"], data["metadata_data"])
        )
        if _matches_metadata_filter(metadata, filter_criteria):
            matches.append((snapshot, metadata))
    return matches


def _full_matches(matches: Sequence[_Match], found: Sequence[Any]) -> List[_Match]:
    """Pair matches of a metadata-only scan with their full snapshots.

    `found` is the batch get of the matches. It comes back in no particular
    order, and a checkpoint deleted since the scan comes back as missing.
    """
    full = {snapshot.reference.path: snapshot for snapshot in found if snapshot.exists}
    return [
        (full[snapshot.reference.path], metadata)
        for snapshot, metadata in matches
        if snapshot.reference.path in full
    ]


def _list_bounds(
    config: Optional[RunnableConfig], before: Optional[RunnableConfig]
) -> Tuple[Optional[str], Optional[str]]:
    """Extract the exact checkpoint ID and the `before` cursor of a listing."""
    target_id = (config or {}).get("configurable", {}).get("checkpoint_id")
    before_id = (before or {}).get("configurable", {}).get("checkpoint_id")
    return target_id, before_id


def _page_size(
    filter_criteria: Optional[Dict[str, Any]], remaining: Optional[int]
) -> int:
    if filter_criteria:
        return FILTER_SCAN_PAGE_SIZE
    if remaining is None:
        return LIST_PAGE_SIZE
    return min(LIST_PAGE_SIZE, remaining)


def _checkpoint_page_query(
    checkpoints: Any, cursor: Optional[str], page_size: int, metadata_only: bool
) -> Any:
    """Query one page of checkpoints, newest first, older than `cursor`."""
    query = checkpoints.order_by("checkpoint_id", direction=firestore.Query.DESCENDING)
    if cursor is not None:
        query = query.where(filter=FieldFilter("checkpoint_id", "<", cursor))
    if metadata_only:
        query = query.select(_METADATA_FIELDS)
    return query.limit(page_size)


def _pending_chunk_refs(
    cp_ref: Any, rows: Sequence[Tuple[str, Dict[str, Any]]]
) -> List[Any]:
    """References of every chunk document needed by a checkpoint's writes."""
    refs: List[Any] = []
    for doc_id, data in rows:
        refs.extend(_stored_chunk_refs(cp_ref, doc_id, data))
    return refs


def _decode_pending_writes(
    serde: SerializerProtocol,
    cp_ref: Any,
    rows: Sequence[Tuple[str, Dict[str, Any]]],
    chunk_data: Dict[str, bytes],
) -> List[PendingWrite]:
    """Order pending writes by (task_path, task_id, idx) and decode them."""
    ordered = sorted(
        rows,
        key=lambda row: (row[1].get("task_path", ""), row[1]["task_id"], row[1]["idx"]),
    )
    pending: List[PendingWrite] = []
    for doc_id, data in ordered:
        refs = _stored_chunk_refs(cp_ref, doc_id, data)
        if refs:
            value = _join_chunks(refs, chunk_data, f"Pending write '{doc_id}'")
        else:
            value = data["value_data"]
        pending.append(
            (
                data["task_id"],
                data["channel"],
                serde.loads_typed((data["value_type"], value)),
            )
        )
    return pending


def _build_checkpoint_tuple(
    serde: SerializerProtocol,
    data: Dict[str, Any],
    payload: bytes,
    pending_writes: List[PendingWrite],
    metadata: Optional[CheckpointMetadata] = None,
) -> CheckpointTuple:
    """Assemble a CheckpointTuple from a checkpoint document and its parts."""
    thread_id: str = data["thread_id"]
    checkpoint_ns: str = data["checkpoint_ns"]
    parent_checkpoint_id: Optional[str] = data.get("parent_checkpoint_id")

    checkpoint = cast(Checkpoint, serde.loads_typed((data["checkpoint_type"], payload)))
    resolved_metadata: CheckpointMetadata = (
        metadata
        if metadata is not None
        else serde.loads_typed((data["metadata_type"], data["metadata_data"]))
    )
    parent_config: Optional[RunnableConfig] = (
        {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_ns": checkpoint_ns,
                "checkpoint_id": parent_checkpoint_id,
            }
        }
        if parent_checkpoint_id
        else None
    )
    return CheckpointTuple(
        config={
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_ns": checkpoint_ns,
                "checkpoint_id": data["checkpoint_id"],
            }
        },
        checkpoint=checkpoint,
        metadata=resolved_metadata,
        parent_config=parent_config,
        pending_writes=pending_writes,
    )


class _Head(NamedTuple):
    """The newest checkpoint of one namespace, as `prune` needs it."""

    checkpoints: Any
    ref: Any
    checkpoint_ns: str
    checkpoint_id: str
    parent_checkpoint_id: Optional[str]
    root_checkpoint_id: Optional[str]
    uses_delta_channel: bool


class _RunDeletion:
    """What deleting the checkpoints of some runs does to one namespace.

    `doomed` maps the IDs of the checkpoints to delete to their references.
    """

    def __init__(self, serde: SerializerProtocol, doomed: Dict[str, Any]) -> None:
        self._serde = serde
        self._doomed = doomed
        self.doomed: List[Any] = list(doomed.values())
        self.orphaned: List[Any] = []
        self.blocked_thread: Optional[str] = None

    def add_later(self, snapshot: Any) -> None:
        """Take in a checkpoint stored after the oldest doomed one."""
        data = snapshot.to_dict() or {}
        if data["checkpoint_id"] in self._doomed:
            return
        metadata: CheckpointMetadata = self._serde.loads_typed(
            (data["metadata_type"], data["metadata_data"])
        )
        if _rebuilds_from_ancestors(metadata):
            self.blocked_thread = data["thread_id"]
        if data.get("parent_checkpoint_id") in self._doomed:
            self.orphaned.append(snapshot.reference)


def _rebuilds_from_ancestors(metadata: CheckpointMetadata) -> bool:
    """Whether a checkpoint needs older ones to rebuild a DeltaChannel value."""
    return bool(cast(Dict[str, Any], metadata).get(_DELTA_COUNTERS_KEY))


def _uses_delta_channel(checkpoint: Checkpoint, metadata: CheckpointMetadata) -> bool:
    """Whether a checkpoint was written by a graph with a DeltaChannel."""
    if _rebuilds_from_ancestors(metadata):
        return True
    if _DeltaSnapshot is None:
        return False
    return any(
        isinstance(value, _DeltaSnapshot)
        for value in checkpoint["channel_values"].values()
    )


def _head(
    serde: SerializerProtocol, checkpoints: Any, snapshot: Any, payload: bytes
) -> _Head:
    data = snapshot.to_dict() or {}
    checkpoint = cast(Checkpoint, serde.loads_typed((data["checkpoint_type"], payload)))
    metadata: CheckpointMetadata = serde.loads_typed(
        (data["metadata_type"], data["metadata_data"])
    )
    parents = cast(Dict[str, Any], metadata).get("parents") or {}
    return _Head(
        checkpoints=checkpoints,
        ref=snapshot.reference,
        checkpoint_ns=data["checkpoint_ns"],
        checkpoint_id=data["checkpoint_id"],
        parent_checkpoint_id=data.get("parent_checkpoint_id"),
        root_checkpoint_id=parents.get(""),
        uses_delta_channel=_uses_delta_channel(checkpoint, metadata),
    )


def _prune_thread_ids(thread_ids: Sequence[str], strategy: str) -> List[str]:
    """Check the arguments of `prune` and return the thread IDs as strings."""
    if isinstance(thread_ids, str):
        raise TypeError("thread_ids must be a sequence of thread IDs, not a str")
    if strategy not in PRUNE_STRATEGIES:
        raise ValueError(f"Unknown prune strategy: {strategy!r}")
    return [str(thread_id) for thread_id in thread_ids]


def _refuse_delta_threads(threads: Sequence[Tuple[str, Sequence[_Head]]]) -> None:
    delta = sorted(
        thread_id
        for thread_id, heads in threads
        if any(head.uses_delta_channel for head in heads)
    )
    if delta:
        raise NotImplementedError(
            "keep_latest can't prune threads that use a DeltaChannel: "
            + ", ".join(delta)
        )


def _older_checkpoints_query(head: _Head) -> Any:
    """Query the IDs of the checkpoints stored before the head of a namespace.

    A checkpoint that a run stores while its thread is pruned has a later ID,
    so it is never among them.
    """
    older = FieldFilter("checkpoint_id", "<", head.checkpoint_id)
    return head.checkpoints.where(filter=older).select(_ID_FIELDS)


def _checkpoint_ids(snapshots: Sequence[Any]) -> Set[str]:
    return {(snapshot.to_dict() or {})["checkpoint_id"] for snapshot in snapshots}


def _finished_subgraph_calls(
    heads: Sequence[_Head], pruned_root_ids: Set[str]
) -> Set[str]:
    """Namespaces of the subgraph calls that go away with a root checkpoint.

    Each call of a subgraph has a namespace of its own, named after the task
    that made the call (`node:task_id`), and records the root graph checkpoint
    it started from. A subgraph compiled with `checkpointer=True` has no task
    ID in its namespace: its state outlives a call, so it is not one of these.
    """
    return {
        head.checkpoint_ns
        for head in heads
        if ":" in head.checkpoint_ns and head.root_checkpoint_id in pruned_root_ids
    }


def _run_id_list(run_ids: Sequence[str]) -> List[str]:
    """Check the argument of `delete_for_runs` and return distinct run IDs."""
    if isinstance(run_ids, str):
        raise TypeError("run_ids must be a sequence of run IDs, not a str")
    return sorted({str(run_id) for run_id in run_ids})


def _run_queries(checkpoint_group: Any, run_ids: Sequence[str]) -> List[Any]:
    """Queries that find the checkpoints of the given runs in any thread."""
    return [
        checkpoint_group.where(
            filter=FieldFilter("run_id", "in", list(run_ids[i : i + _MAX_IN_VALUES]))
        ).select(_ID_FIELDS)
        for i in range(0, len(run_ids), _MAX_IN_VALUES)
    ]


def _add_run_checkpoint(
    found: Dict[str, Dict[str, Any]], collection_name: str, snapshot: Any
) -> None:
    """Record a checkpoint found by run ID under the path of its namespace.

    A collection group query reads every collection with the checkpoint
    collection's name in the database, so a checkpoint that another saver keeps
    under a different top-level collection is left out.
    """
    segments = snapshot.reference.path.split("/")
    # {collection}/{thread}/langgraph_namespaces/{ns}/langgraph_checkpoints/{id}
    if segments[:-5] != collection_name.split("/"):
        return
    checkpoint_id = (snapshot.to_dict() or {})["checkpoint_id"]
    found.setdefault("/".join(segments[:-1]), {})[checkpoint_id] = snapshot.reference


def _later_checkpoints_query(doomed: Dict[str, Any]) -> Any:
    """Query the lineage of what a namespace stored after its oldest doomed ID."""
    checkpoints = next(iter(doomed.values())).parent
    later = FieldFilter("checkpoint_id", ">", min(doomed))
    return checkpoints.where(filter=later).select(_LINEAGE_FIELDS)


def _refuse_blocked_run_deletions(deletions: Sequence[_RunDeletion]) -> None:
    blocked = sorted(
        {
            deletion.blocked_thread
            for deletion in deletions
            if deletion.blocked_thread is not None
        }
    )
    if blocked:
        raise NotImplementedError(
            "delete_for_runs can't delete checkpoints that a later checkpoint "
            "rebuilds a DeltaChannel from: " + ", ".join(blocked)
        )
