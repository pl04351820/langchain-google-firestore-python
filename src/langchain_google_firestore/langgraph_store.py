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

"""LangGraph store backed by Google Cloud Firestore."""

from __future__ import annotations

import asyncio
import hashlib
import json
import operator
import re
import uuid
from collections.abc import Iterable, Sequence
from datetime import datetime, timedelta, timezone
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    List,
    NamedTuple,
    Optional,
    Set,
    Tuple,
    cast,
)
from urllib.parse import quote

from google.api_core.exceptions import FailedPrecondition, NotFound
from google.cloud import firestore  # type: ignore
from google.cloud.firestore_v1.base_query import FieldFilter  # type: ignore
from google.cloud.firestore_v1.base_vector_query import (  # type: ignore
    DistanceMeasure,
)
from google.cloud.firestore_v1.vector import Vector  # type: ignore
from langgraph.store.base import (
    BaseStore,
    GetOp,
    IndexConfig,
    InvalidNamespaceError,
    Item,
    ListNamespacesOp,
    MatchCondition,
    Op,
    PutOp,
    Result,
    SearchItem,
    SearchOp,
    TTLConfig,
    ensure_embeddings,
    get_text_at_path,
    tokenize_path,
)

from .common import async_client_with_user_agent, client_with_user_agent
from .langgraph_checkpoint_utils import (
    WRITE_BATCH_SIZE,
    _AsyncBatchWriter,
    _BatchWriter,
    _grpc_transport,
)
from .version import __version__

if TYPE_CHECKING:
    from google.cloud.firestore import AsyncClient, Client  # type: ignore

USER_AGENT = "langchain-google-firestore-python:store/" + __version__
DEFAULT_COLLECTION = "LangGraphStore"
VECTOR_COLLECTION_SUFFIX = "Vectors"

SCAN_PAGE_SIZE = 100
NAMESPACE_PAGE_SIZE = 50
# Firestore's limits on vector search.
MAX_VECTOR_DIMENSIONS = 2048
MAX_NEAREST_NEIGHBORS = 1000

# A semantic search asks for more neighbours than it returns, because several
# vectors can belong to one item and some hits are dropped by the filter.
_NEIGHBOR_FACTOR = 4
_MIN_NEIGHBORS = 20

# An item's document ID is its namespace and key:
#
#     $users$u1!profile        namespace ("users", "u1"), key "profile"
#
# Labels and keys are percent-encoded, which leaves no character below "%",
# so "!", "#" and "$" can only be the separators written here. They sort
# before "%" and therefore before every label character. Sorted by ID, the
# items of a namespace come first, then the namespaces below it, and nothing
# else falls in between: a namespace and everything under it is one ID range.
_LABEL_MARK = "$"
_KEY_MARK = "!"
_HASHED_KEY_MARK = "#"
_AFTER_KEYS = '"'
_AFTER_SUBTREE = "%"
_MAX_NAMESPACE_ID_BYTES = 1200
_MAX_ITEM_ID_BYTES = 1400
# The ID of a vector document ends in the number of the vector within its
# item, always written with this many digits: sorted by ID, the vectors of an
# item are then in the order of their numbers, and those from some number on
# are one ID range.
_VECTOR_NUMBER_DIGITS = 7
_MAX_ITEM_VECTORS = 10**_VECTOR_NUMBER_DIGITS

_NAME = "__name__"
_DISTANCE_FIELD = "distance"
_RESERVED_FIELD_NAME = re.compile(r"__.*__")
_MAX_NATIVE_DEPTH = 18
# Firestore limits the path of a field: the names from the top of the document
# down to the field, with one byte between them. An element of a list counts
# as an empty name.
_MAX_FIELD_PATH_BYTES = 1500
_INT64_MIN, _INT64_MAX = -(2**63), 2**63 - 1

_RANGE_OPERATORS: Dict[str, Callable[[Any, Any], bool]] = {
    "$gt": operator.gt,
    "$gte": operator.ge,
    "$lt": operator.lt,
    "$lte": operator.le,
}
_OPERATORS = {"$eq", "$ne", *_RANGE_OPERATORS}

# How a commit fails when one of its writes finds its document changed:
# NOT_FOUND for an `update` of a document that is gone, FAILED_PRECONDITION
# for a delete of a document that was written again. Against a real database
# such a call has also been seen to end as RESOURCE_EXHAUSTED with Firestore's
# code only in its status details; google-api-core raises ValueError for that
# mismatch. A ValueError can have other causes, so none of these is taken at
# its word: the caller reads which of its documents changed, and raises the
# error again if none did.
_WRITE_REJECTED = (NotFound, FailedPrecondition, ValueError)

# (kind, document reference, document data); kind is "set", "update" or "delete".
_WriteOp = Tuple[str, Any, Optional[Dict[str, Any]]]


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


# ---------------------------------------------------------------------------
# Namespaces and document IDs
# ---------------------------------------------------------------------------


def _check_labels(labels: Sequence[str]) -> None:
    """Apply the label rules of `BaseStore` to ops passed straight to `batch`."""
    for label in labels:
        if not isinstance(label, str):
            raise InvalidNamespaceError(
                f"Invalid namespace label '{label}' found in {tuple(labels)}. "
                f"Namespace labels must be strings, but got {type(label).__name__}."
            )
        if not label:
            raise InvalidNamespaceError(
                f"Namespace labels cannot be empty strings. Got {tuple(labels)}"
            )
        if "." in label or "\x00" in label:
            raise InvalidNamespaceError(
                f"Invalid namespace label '{label}' found in {tuple(labels)}. "
                "Namespace labels cannot contain periods ('.') or NUL bytes."
            )


def _namespace_id(namespace: Sequence[str]) -> str:
    """Encode a namespace as the start of a document ID."""
    encoded = "".join(_LABEL_MARK + quote(label, safe="") for label in namespace)
    if len(encoded) > _MAX_NAMESPACE_ID_BYTES:
        raise InvalidNamespaceError(
            f"Namespace {tuple(namespace)} is too long to be part of a Firestore "
            f"document ID: {len(encoded)} bytes encoded, limit "
            f"{_MAX_NAMESPACE_ID_BYTES}."
        )
    return encoded


def _item_id(namespace: Sequence[str], key: str) -> str:
    """Document ID of the item with this namespace and key."""
    prefix = _namespace_id(namespace) + _KEY_MARK
    encoded = prefix + quote(key, safe="")
    if len(encoded) > _MAX_ITEM_ID_BYTES:
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
        encoded = prefix + _HASHED_KEY_MARK + digest
    return encoded


def _vector_id(item_id: str, index: int) -> str:
    return f"{item_id}{_KEY_MARK}{index:0{_VECTOR_NUMBER_DIGITS}d}"


def _subtree_range(namespace: Sequence[str]) -> Tuple[str, str]:
    """The ID range [start, end) of a namespace and of every namespace below it."""
    base = _namespace_id(namespace)
    if not base:
        return _LABEL_MARK, _AFTER_SUBTREE
    return base + _KEY_MARK, base + _AFTER_SUBTREE


def _id_range_query(
    collection: Any, start: str, end: str, after_start: bool = False
) -> Any:
    """Query the documents whose ID is in [start, end), in ID order.

    With `after_start`, the range begins just after `start` instead.
    """
    lower = FieldFilter(_NAME, ">" if after_start else ">=", collection.document(start))
    upper = FieldFilter(_NAME, "<", collection.document(end))
    return collection.where(filter=lower).where(filter=upper)


# ---------------------------------------------------------------------------
# Values
# ---------------------------------------------------------------------------


def _is_native(value: Any, depth: int = 0, path_bytes: int = len("value")) -> bool:
    """Whether Firestore can hold a JSON value as a field of its own types.

    Firestore has no array directly inside an array, no empty or `__x__` map
    key, no integer beyond 64 bits, at most 20 levels of nesting, and no field
    path over 1,500 bytes. `path_bytes` is the size of the path down to
    `value`; an item's value is the field `value` of its document.
    """
    if value is None or isinstance(value, (bool, float, str)):
        return True
    if isinstance(value, int):
        return _INT64_MIN <= value <= _INT64_MAX
    if depth >= _MAX_NATIVE_DEPTH:
        return False
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str) or not key:
                return False
            if _RESERVED_FIELD_NAME.fullmatch(key):
                return False
            key_path_bytes = path_bytes + 1 + len(key.encode("utf-8"))
            if key_path_bytes > _MAX_FIELD_PATH_BYTES:
                return False
            if not _is_native(item, depth + 1, key_path_bytes):
                return False
        return True
    if isinstance(value, (list, tuple)):
        return all(
            not isinstance(item, (list, tuple))
            and _is_native(item, depth + 1, path_bytes + 1)
            for item in value
        )
    return False


def _value_fields(value: Dict[str, Any]) -> Dict[str, Any]:
    """The fields that store an item's value."""
    if _is_native(value):
        return {"value": value}
    return {"value_json": json.dumps(value, ensure_ascii=False)}


def _stored_value(data: Dict[str, Any]) -> Dict[str, Any]:
    if "value_json" in data:
        return cast(Dict[str, Any], json.loads(data["value_json"]))
    return cast(Dict[str, Any], data.get("value") or {})


def _item(snapshot: Any) -> Item:
    data = snapshot.to_dict() or {}
    # Firestore records when a document was created, and an overwrite keeps
    # that time. `updated_at` is a server timestamp of the last put; it is
    # rounded down to the millisecond, so on a new item it can fall just
    # before the creation time.
    created_at = snapshot.create_time
    return Item(
        value=_stored_value(data),
        key=data["key"],
        namespace=tuple(data["namespace"]),
        created_at=created_at,
        updated_at=max(data.get("updated_at") or snapshot.update_time, created_at),
    )


def _search_item(snapshot: Any, score: Optional[float]) -> SearchItem:
    item = _item(snapshot)
    return SearchItem(
        namespace=item.namespace,
        key=item.key,
        value=item.value,
        created_at=item.created_at,
        updated_at=item.updated_at,
        score=score,
    )


def _is_expired(data: Dict[str, Any], now: datetime) -> bool:
    expires_at = data.get("expires_at")
    return expires_at is not None and expires_at <= now


# ---------------------------------------------------------------------------
# Filters
# ---------------------------------------------------------------------------


def _check_filter(filter_: Optional[Dict[str, Any]]) -> None:
    """Reject a filter with an operator that is not supported."""
    for expected in (filter_ or {}).values():
        _check_condition(expected)


def _check_condition(expected: Any) -> None:
    if not isinstance(expected, dict):
        return
    if any(str(key).startswith("$") for key in expected):
        for name in expected:
            if name not in _OPERATORS:
                raise ValueError(f"Unsupported operator: {name}")
        return
    for nested in expected.values():
        _check_condition(nested)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _same(left: Any, right: Any) -> bool:
    """Whether two JSON values are equal.

    As in JSON, and unlike Python's `==`, `True` is not `1`.
    """
    if isinstance(left, bool) or isinstance(right, bool):
        return left is right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _same(left[key], right[key]) for key in left
        )
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        return len(left) == len(right) and all(map(_same, left, right))
    return bool(left == right)


def _apply_operator(actual: Any, name: str, operand: Any) -> bool:
    if name == "$eq":
        return _same(actual, operand)
    if name == "$ne":
        return not _same(actual, operand)
    # Order is only defined between two numbers or between two strings. A
    # missing field, or a value of another type, matches no range.
    comparable = (_is_number(actual) and _is_number(operand)) or (
        isinstance(actual, str) and isinstance(operand, str)
    )
    return comparable and _RANGE_OPERATORS[name](actual, operand)


def _matches_condition(actual: Any, expected: Any) -> bool:
    """Compare one field of a value with a filter condition.

    A plain condition is an equality test: a dict matches a dict that contains
    it, a list matches a list of the same length item by item, and a missing
    field equals `None`.
    """
    if isinstance(expected, dict):
        if any(str(key).startswith("$") for key in expected):
            return all(
                _apply_operator(actual, name, operand)
                for name, operand in expected.items()
            )
        return isinstance(actual, dict) and all(
            _matches_condition(actual.get(key), nested)
            for key, nested in expected.items()
        )
    if isinstance(expected, (list, tuple)):
        return (
            isinstance(actual, (list, tuple))
            and len(actual) == len(expected)
            and all(_matches_condition(a, e) for a, e in zip(actual, expected))
        )
    return _same(actual, expected)


def _matches_filter(value: Dict[str, Any], filter_: Optional[Dict[str, Any]]) -> bool:
    return all(
        _matches_condition(value.get(key), expected)
        for key, expected in (filter_ or {}).items()
    )


def _visible(snapshot: Any, op: SearchOp, now: datetime, omit_expired: bool) -> bool:
    """Whether a stored item belongs in the results of a search."""
    data = snapshot.to_dict() or {}
    if omit_expired and _is_expired(data, now):
        return False
    return _matches_filter(_stored_value(data), op.filter)


# ---------------------------------------------------------------------------
# Namespace listing
# ---------------------------------------------------------------------------


def _matches_namespace(condition: MatchCondition, namespace: Tuple[str, ...]) -> bool:
    """Whether a namespace starts (or ends) with a path; `*` is any one label."""
    path = condition.path
    if len(namespace) < len(path):
        return False
    if condition.match_type == "prefix":
        pairs = zip(namespace, path)
    elif condition.match_type == "suffix":
        pairs = zip(reversed(namespace), reversed(path))
    else:
        raise ValueError(f"Unsupported match type: {condition.match_type}")
    return all(wanted in ("*", label) for label, wanted in pairs)


def _listing_range(conditions: Sequence[MatchCondition]) -> Tuple[str, str]:
    """The smallest ID range that holds every namespace the conditions accept."""
    longest: Tuple[str, ...] = ()
    for condition in conditions:
        if condition.match_type != "prefix":
            continue
        labels: List[str] = []
        for label in condition.path:
            if label == "*":
                break
            labels.append(label)
        if len(labels) > len(longest):
            longest = tuple(labels)
    return _subtree_range(longest)


class _NamespaceScan:
    """Collects the distinct namespaces of items read in ID order.

    Items of one namespace are next to each other in ID order, and so are the
    namespaces that shorten to the same `max_depth` labels, so a namespace is
    new exactly when it differs from the last one collected.
    """

    def __init__(self, op: ListNamespacesOp, now: datetime, omit_expired: bool) -> None:
        self._conditions = op.match_conditions or ()
        self._max_depth = op.max_depth
        self._wanted = op.offset + op.limit
        self._offset = op.offset
        self._now = now
        self._omit_expired = omit_expired
        self._found: List[Tuple[str, ...]] = []
        # Where the next page starts, and whether it starts after that ID.
        self.start, self.end = _listing_range(self._conditions)
        self.after_start = False

    @property
    def done(self) -> bool:
        return len(self._found) >= self._wanted or self.start >= self.end

    @property
    def result(self) -> List[Tuple[str, ...]]:
        return self._found[self._offset : self._wanted]

    def _shortened(self, namespace: Tuple[str, ...]) -> Tuple[str, ...]:
        return namespace if self._max_depth is None else namespace[: self._max_depth]

    def add_page(self, page: Sequence[Any]) -> None:
        """Take a page of items and move the start of the next page."""
        counted = False
        namespace: Tuple[str, ...] = ()
        for snapshot in page:
            data = snapshot.to_dict() or {}
            namespace = tuple(data["namespace"])
            counted = not (self._omit_expired and _is_expired(data, self._now))
            if not counted:
                continue
            if not all(_matches_namespace(c, namespace) for c in self._conditions):
                continue
            shortened = self._shortened(namespace)
            if not self._found or self._found[-1] != shortened:
                self._found.append(shortened)

        if len(page) < NAMESPACE_PAGE_SIZE:
            # A page that is not full is the last one.
            self.start = self.end
            return
        shortened = self._shortened(namespace)
        if not counted:
            # The last item has expired, but a later item of its namespace may
            # not have: read on from the item after it.
            self.start, self.after_start = page[-1].id, True
        elif shortened != namespace and self._found and self._found[-1] == shortened:
            # Everything else below the shortened namespace would repeat it.
            self.start = _namespace_id(shortened) + _AFTER_SUBTREE
            self.after_start = False
        else:
            # The other items of the last namespace would repeat it.
            self.start = _namespace_id(namespace) + _AFTER_KEYS
            self.after_start = False


# ---------------------------------------------------------------------------
# Vectors
# ---------------------------------------------------------------------------


class _Hit(NamedTuple):
    """A stored vector returned by a nearest-neighbour query."""

    item_id: str
    version: str
    distance: float


def _hit(snapshot: Any) -> _Hit:
    data = snapshot.to_dict() or {}
    return _Hit(data["item"], data["version"], data[_DISTANCE_FIELD])


def _rank(
    hits: Sequence[_Hit],
    snapshots: Dict[str, Any],
    op: SearchOp,
    now: datetime,
    omit_expired: bool,
) -> List[Tuple[Any, float]]:
    """Turn nearest vectors into (item, score) pairs, best first.

    An item is scored by its nearest vector. A vector is ignored when its item
    is gone or has been written again since, which is how vectors left behind
    by an overwrite or a delete stay out of the results.
    """
    ranked: List[Tuple[Any, float]] = []
    seen = set()
    for hit in hits:
        snapshot = snapshots.get(hit.item_id)
        if snapshot is None or not snapshot.exists or hit.item_id in seen:
            continue
        if (snapshot.to_dict() or {}).get("vector_version") != hit.version:
            continue
        seen.add(hit.item_id)
        if _visible(snapshot, op, now, omit_expired):
            ranked.append((snapshot, 1.0 - hit.distance))
    return ranked


def _neighbor_count(wanted: int) -> int:
    return min(MAX_NEAREST_NEIGHBORS, max(wanted * _NEIGHBOR_FACTOR, _MIN_NEIGHBORS))


def _nearest_query(
    vectors: Any, namespace_prefix: Sequence[str], embedding: Sequence[float], k: int
) -> Any:
    start, end = _subtree_range(namespace_prefix)
    in_subtree = vectors.where(filter=FieldFilter("namespace_path", ">=", start)).where(
        filter=FieldFilter("namespace_path", "<", end)
    )
    return in_subtree.find_nearest(
        vector_field="embedding",
        query_vector=Vector(embedding),
        limit=k,
        distance_measure=DistanceMeasure.COSINE,
        distance_result_field=_DISTANCE_FIELD,
    )


def _texts_to_embed(
    op: PutOp, default_fields: Sequence[Tuple[str, Any]]
) -> List[Tuple[str, str]]:
    """The (field, text) pairs of a value that get a vector each."""
    if op.value is None or op.index is False:
        return []
    fields = (
        default_fields
        if op.index is None
        else [(path, _tokenized(path)) for path in op.index]
    )
    texts: List[Tuple[str, str]] = []
    for path, tokens in fields:
        found = get_text_at_path(op.value, tokens)
        if len(found) == 1:
            texts.append((path, found[0]))
        else:
            texts.extend((f"{path}.{i}", text) for i, text in enumerate(found))
    return texts


def _tokenized(path: str) -> Any:
    return path if path == "$" else tokenize_path(path)


# ---------------------------------------------------------------------------
# Writes
# ---------------------------------------------------------------------------


class _PendingPut(NamedTuple):
    """A put or delete, with the texts whose vectors it stores."""

    op: PutOp
    item_id: str
    texts: List[Tuple[str, str]]


def _refresh_writes(snapshot: Any, vectors: Any, now: datetime) -> List[_WriteOp]:
    """Writes that push back the expiry of an item that was just read."""
    data = snapshot.to_dict() or {}
    expires_at = {"expires_at": now + timedelta(minutes=data["ttl_minutes"])}
    writes: List[_WriteOp] = [("update", snapshot.reference, expires_at)]
    for index in range(data.get("vector_count", 0)):
        ref = vectors.document(_vector_id(snapshot.id, index))
        writes.append(("update", ref, expires_at))
    return writes


def _existing_refreshes(
    groups: Sequence[List[_WriteOp]], existing: Set[str]
) -> List[List[_WriteOp]]:
    """Drop the refresh writes whose document is gone.

    `existing` holds the paths of the documents that are still there. The
    first write of a group is the one of the item; when the item is gone, so
    is the group.
    """
    return [
        [write for write in group if write[1].path in existing]
        for group in groups
        if group[0][1].path in existing
    ]


def _delete_if_unchanged(firestore_client: Any, snapshots: Sequence[Any]) -> Any:
    """A batch that deletes documents unless they were written since read."""
    batch = firestore_client.batch()
    for snapshot in snapshots:
        unchanged = firestore_client.write_option(last_update_time=snapshot.update_time)
        batch.delete(snapshot.reference, option=unchanged)
    return batch


def _unchanged(snapshots: Sequence[Any], update_times: Dict[str, Any]) -> List[Any]:
    """The snapshots of the documents that are still as they were read.

    `update_times` maps the path of each document that exists to the time it
    was last written.
    """
    return [
        snapshot
        for snapshot in snapshots
        if update_times.get(snapshot.reference.path) == snapshot.update_time
    ]


class FirestoreStore(BaseStore):
    """LangGraph store backed by Google Cloud Firestore (Native mode).

    Each item is one document. Its ID is built from the namespace and the key,
    so that a namespace and everything below it is one range of document IDs::

        {collection}/$users$u1!profile        namespace ("users", "u1")
        {collection}Vectors/$users$u1!profile!0000000

    `get`, `put` and `delete` address the document directly, `search` reads an
    ID range, and `list_namespaces` walks the IDs. None of them needs an index.

    A value is stored as a Firestore map, so the items are ordinary documents
    that can be read and queried outside LangGraph. A value Firestore cannot
    hold as a map, for example one with an array inside an array, is stored as
    a JSON string instead. An item must fit in one document (1 MiB).

    Semantic search is enabled by `index`. The vectors of an item are stored
    in a second collection, `{collection}Vectors`, one document per indexed
    text, and searched with Firestore's nearest-neighbour query. That query
    needs a vector index; see the data model guide. Vectors use cosine
    distance and can have at most 2048 dimensions.

    Items can expire. Expiry is kept in an `expires_at` field, which a
    Firestore TTL policy on both collections can use to delete expired
    documents. `sweep_ttl` deletes them on demand.

    Args:
        collection: Firestore collection that holds the items.
        client: Synchronous Firestore client. When only this client is given,
            the asynchronous methods run on it in a worker thread.
        async_client: Asynchronous Firestore client. When only this client is
            given, the synchronous methods raise `RuntimeError`.
        index: Semantic search configuration: `dims`, `embed` and optionally
            `fields`. Without it, `query` arguments are ignored.
        ttl: Expiry configuration: `default_ttl` (minutes), `refresh_on_read`
            and `omit_expired`. `sweep_interval_minutes` is not used; no
            background thread is started.

    If neither client is given, default clients are created on first use.
    `close` and `aclose` close the clients created that way, and so does
    leaving a `with` or `async with` block on the store. A client passed to the
    constructor is never closed.

    An asynchronous client belongs to the event loop it makes its first call
    on. To use the store in more than one `asyncio.run()`, let it create its
    client and wrap each run in `async with store:`.
    """

    supports_ttl = True

    def __init__(
        self,
        collection: str = DEFAULT_COLLECTION,
        *,
        client: Optional[Client] = None,
        async_client: Optional[AsyncClient] = None,
        index: Optional[IndexConfig] = None,
        ttl: Optional[TTLConfig] = None,
    ) -> None:
        self.collection_name = collection.strip("/")
        self.vector_collection_name = self.collection_name + VECTOR_COLLECTION_SUFFIX
        self.ttl_config = ttl
        self._omit_expired = bool((ttl or {}).get("omit_expired", False))

        self.index_config = index
        self._embeddings: Any = None
        self._index_fields: List[Tuple[str, Any]] = []
        if index:
            if not 0 < index["dims"] <= MAX_VECTOR_DIMENSIONS:
                raise ValueError(
                    f"Firestore vectors have 1 to {MAX_VECTOR_DIMENSIONS} "
                    f"dimensions, got dims={index['dims']}."
                )
            self._embeddings = ensure_embeddings(index.get("embed"))
            self._index_fields = [
                (path, _tokenized(path)) for path in index.get("fields") or ["$"]
            ]

        self._has_sync_client = client is not None
        self._has_async_client = async_client is not None
        self._client: Optional[Client] = (
            client_with_user_agent(USER_AGENT, client) if client is not None else None
        )
        self._async_client: Optional[AsyncClient] = (
            async_client_with_user_agent(USER_AGENT, async_client)
            if async_client is not None
            else None
        )

    @property
    def client(self) -> Client:
        """The synchronous Firestore client."""
        if self._client is None:
            if self._has_async_client:
                raise RuntimeError(
                    "This FirestoreStore was created with only `async_client`, "
                    "so its synchronous methods are unavailable. Pass `client=` "
                    "as well to use them."
                )
            self._client = client_with_user_agent(USER_AGENT, None)
        return self._client

    @property
    def async_client(self) -> AsyncClient:
        """The asynchronous Firestore client."""
        if self._async_client is None:
            if self._has_sync_client:
                raise RuntimeError(
                    "This FirestoreStore was created with only `client`; its "
                    "asynchronous methods run on that client in a worker "
                    "thread. Pass `async_client=` to use an async client."
                )
            self._async_client = async_client_with_user_agent(USER_AGENT, None)
        return self._async_client

    def close(self) -> None:
        """Close the synchronous client, if this store created it.

        The store stays usable: it creates a new client when it needs one.
        """
        if self._client is not None and not self._has_sync_client:
            client, self._client = self._client, None
            transport = _grpc_transport(client)
            if transport is not None:
                transport.close()

    async def aclose(self) -> None:
        """Close the clients that this store created; see `close`."""
        if self._async_client is not None and not self._has_async_client:
            async_client, self._async_client = self._async_client, None
            transport = _grpc_transport(async_client)
            if transport is not None:
                await transport.close()
        self.close()

    def __enter__(self) -> FirestoreStore:
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()

    async def __aenter__(self) -> FirestoreStore:
        return self

    async def __aexit__(self, *exc_info: Any) -> None:
        await self.aclose()

    # ------------------------------------------------------------------
    # Shared by the synchronous and asynchronous paths
    # ------------------------------------------------------------------

    def _collections(self, firestore_client: Any) -> Tuple[Any, Any]:
        """The item collection and the vector collection."""
        return (
            firestore_client.collection(self.collection_name),
            firestore_client.collection(self.vector_collection_name),
        )

    def _checked(self, ops: Iterable[Op]) -> List[Op]:
        """Validate the ops of a batch before any of them runs."""
        checked = list(ops)
        for op in checked:
            if isinstance(op, PutOp):
                if not op.namespace:
                    raise InvalidNamespaceError("Namespace cannot be empty.")
                _check_labels(op.namespace)
                _namespace_id(op.namespace)
            elif isinstance(op, GetOp):
                _check_labels(op.namespace)
                _namespace_id(op.namespace)
            elif isinstance(op, SearchOp):
                _check_labels(op.namespace_prefix)
                _namespace_id(op.namespace_prefix)
                _check_filter(op.filter)
            elif isinstance(op, ListNamespacesOp):
                for condition in op.match_conditions or ():
                    _check_labels(condition.path)
            else:
                raise ValueError(f"Unknown operation type: {type(op)}")
        return checked

    def _pending_puts(self, ops: Sequence[Op]) -> List[_PendingPut]:
        """The puts of a batch; the last put of an item replaces earlier ones."""
        latest: Dict[str, _PendingPut] = {}
        for op in ops:
            if isinstance(op, PutOp):
                item_id = _item_id(op.namespace, op.key)
                texts = (
                    _texts_to_embed(op, self._index_fields)
                    if self._embeddings is not None
                    else []
                )
                if len(texts) > _MAX_ITEM_VECTORS:
                    raise ValueError(
                        f"Item {op.key!r} of {op.namespace} has {len(texts)} texts "
                        f"to embed, more than the {_MAX_ITEM_VECTORS} vectors an "
                        "item can have."
                    )
                latest[item_id] = _PendingPut(op, item_id, texts)
        return list(latest.values())

    def _checked_vectors(
        self, texts: Sequence[str], vectors: Sequence[Sequence[float]]
    ) -> Dict[str, Sequence[float]]:
        dims = cast(IndexConfig, self.index_config)["dims"]
        for vector in vectors:
            if len(vector) != dims:
                raise ValueError(
                    f"The embedding function returned a vector of {len(vector)} "
                    f"dimensions, but the store was created with dims={dims}."
                )
        return dict(zip(texts, vectors))

    def _checked_query_vector(self, vector: Sequence[float]) -> Sequence[float]:
        return self._checked_vectors(["query"], [vector])["query"]

    def _put_writes(
        self,
        pending: _PendingPut,
        vectors_by_text: Dict[str, Sequence[float]],
        collections: Tuple[Any, Any],
        now: datetime,
    ) -> List[_WriteOp]:
        """Writes that store one item: its vectors first, its document last.

        The item document names the version of its vectors, so vectors written
        before the document is, or left over from an earlier put, are never
        matched to it.
        """
        items, vectors = collections
        op, item_id, texts = pending
        namespace_path = _namespace_id(op.namespace) + _KEY_MARK
        expiry: Dict[str, Any] = {}
        if op.ttl is not None:
            expiry = {
                "ttl_minutes": float(op.ttl),
                "expires_at": now + timedelta(minutes=op.ttl),
            }
        version = uuid.uuid4().hex

        writes: List[_WriteOp] = []
        for index, (field, text) in enumerate(texts):
            vector_document: Dict[str, Any] = {
                "item": item_id,
                "namespace_path": namespace_path,
                "field": field,
                "version": version,
                "embedding": Vector(vectors_by_text[text]),
            }
            if expiry:
                vector_document["expires_at"] = expiry["expires_at"]
            ref = vectors.document(_vector_id(item_id, index))
            writes.append(("set", ref, vector_document))

        item_document: Dict[str, Any] = {
            "namespace": list(op.namespace),
            "key": op.key,
            **_value_fields(dict(cast(Dict[str, Any], op.value))),
            "updated_at": firestore.SERVER_TIMESTAMP,
            "vector_count": len(texts),
            **expiry,
        }
        if texts:
            item_document["vector_version"] = version
        writes.append(("set", items.document(item_id), item_document))
        return writes

    def _leftover_vectors_query(self, vectors: Any, item_id: str, keep: int) -> Any:
        """Query the names of the vector documents of an item from `keep` on."""
        start = _vector_id(item_id, keep)
        return _id_range_query(vectors, start, item_id + _AFTER_KEYS).select([_NAME])

    # ------------------------------------------------------------------
    # Synchronous
    # ------------------------------------------------------------------

    def batch(self, ops: Iterable[Op]) -> List[Result]:
        """Run a batch of operations.

        Reads see the store as it was before the batch; writes are applied
        after them, and the last write of an item wins.
        """
        checked = self._checked(ops)
        pending = self._pending_puts(checked)
        collections = self._collections(self.client)
        items, vectors = collections
        now = _utcnow()
        results: List[Result] = [None] * len(checked)
        read: Dict[str, Any] = {}

        gets = [(i, op) for i, op in enumerate(checked) if isinstance(op, GetOp)]
        if gets:
            ids = {_item_id(get.namespace, get.key) for _, get in gets}
            refs = [items.document(item_id) for item_id in sorted(ids)]
            fetched = {snap.id: snap for snap in self.client.get_all(refs)}
            for i, get in gets:
                snapshot = fetched[_item_id(get.namespace, get.key)]
                results[i] = self._got(snapshot, get, now, read)

        for i, op in enumerate(checked):
            if isinstance(op, SearchOp):
                found = self._search_sync(op, collections, now)
                results[i] = [_search_item(snap, score) for snap, score in found]
                if op.refresh_ttl:
                    read.update({snap.id: snap for snap, _ in found})
            elif isinstance(op, ListNamespacesOp):
                results[i] = self._list_namespaces_sync(op, items, now)

        self._refresh_sync(list(read.values()), vectors, now)
        self._put_sync(pending, collections, now)
        return results

    def _got(
        self, snapshot: Any, op: GetOp, now: datetime, read: Dict[str, Any]
    ) -> Optional[Item]:
        if not snapshot.exists:
            return None
        if self._omit_expired and _is_expired(snapshot.to_dict() or {}, now):
            return None
        if op.refresh_ttl:
            read[snapshot.id] = snapshot
        return _item(snapshot)

    def _search_sync(
        self, op: SearchOp, collections: Tuple[Any, Any], now: datetime
    ) -> List[Tuple[Any, Optional[float]]]:
        if op.limit <= 0:
            return []
        if op.query and self._embeddings is not None:
            embedding = self._checked_query_vector(
                self._embeddings.embed_query(op.query)
            )
            return cast(
                List[Tuple[Any, Optional[float]]],
                self._nearest_sync(op, embedding, collections, now),
            )
        return [(snap, None) for snap in self._scan_sync(op, collections[0], now)]

    def _scan_sync(self, op: SearchOp, items: Any, now: datetime) -> List[Any]:
        """Items under a namespace prefix, in ID order."""
        start, end = _subtree_range(op.namespace_prefix)
        if not op.filter and not self._omit_expired:
            query = _id_range_query(items, start, end)
            return list(query.offset(op.offset).limit(op.limit).stream())

        found: List[Any] = []
        skipped = 0
        after_start = False
        while True:
            page = list(
                _id_range_query(items, start, end, after_start)
                .limit(SCAN_PAGE_SIZE)
                .stream()
            )
            for snapshot in page:
                if not _visible(snapshot, op, now, self._omit_expired):
                    continue
                if skipped < op.offset:
                    skipped += 1
                    continue
                found.append(snapshot)
                if len(found) == op.limit:
                    return found
            if len(page) < SCAN_PAGE_SIZE:
                return found
            start, after_start = page[-1].id, True

    def _nearest_sync(
        self,
        op: SearchOp,
        embedding: Sequence[float],
        collections: Tuple[Any, Any],
        now: datetime,
    ) -> List[Tuple[Any, float]]:
        """Items under a namespace prefix, nearest to an embedding first."""
        items, vectors = collections
        wanted = op.offset + op.limit
        k = _neighbor_count(wanted)
        snapshots: Dict[str, Any] = {}
        while True:
            query = _nearest_query(vectors, op.namespace_prefix, embedding, k)
            hits = [_hit(snapshot) for snapshot in query.stream()]
            unread = sorted({hit.item_id for hit in hits} - set(snapshots))
            if unread:
                refs = [items.document(item_id) for item_id in unread]
                snapshots.update({snap.id: snap for snap in self.client.get_all(refs)})
            ranked = _rank(hits, snapshots, op, now, self._omit_expired)
            if len(ranked) >= wanted or len(hits) < k or k >= MAX_NEAREST_NEIGHBORS:
                return ranked[op.offset : wanted]
            k = min(MAX_NEAREST_NEIGHBORS, k * _NEIGHBOR_FACTOR)

    def _list_namespaces_sync(
        self, op: ListNamespacesOp, items: Any, now: datetime
    ) -> List[Tuple[str, ...]]:
        scan = _NamespaceScan(op, now, self._omit_expired)
        while not scan.done:
            query = _id_range_query(items, scan.start, scan.end, scan.after_start)
            page = query.select(["namespace", "expires_at"]).limit(NAMESPACE_PAGE_SIZE)
            scan.add_page(list(page.stream()))
        return scan.result

    def _refresh_sync(
        self, snapshots: Sequence[Any], vectors: Any, now: datetime
    ) -> None:
        """Push back the expiry of items that were read and have a TTL."""
        groups = [
            _refresh_writes(snapshot, vectors, now)
            for snapshot in snapshots
            if (snapshot.to_dict() or {}).get("ttl_minutes") is not None
        ]
        while groups:
            writer = _BatchWriter(self.client)
            try:
                for group in groups:
                    for kind, ref, data in group:
                        writer.add(kind, ref, data)
                writer.flush()
                return
            except _WRITE_REJECTED:
                # An item or a vector was deleted since it was read: refresh
                # what is left.
                refs = [ref for group in groups for _, ref, _ in group]
                existing = set(self._update_times_sync(refs))
                remaining = _existing_refreshes(groups, existing)
                if sum(map(len, remaining)) == len(refs):
                    raise
                groups = remaining

    def _update_times_sync(self, refs: Sequence[Any]) -> Dict[str, Any]:
        """When each document was last written, by path; only those that exist."""
        found = self.client.get_all(refs, field_paths=["expires_at"])
        return {snap.reference.path: snap.update_time for snap in found if snap.exists}

    def _put_sync(
        self,
        pending: Sequence[_PendingPut],
        collections: Tuple[Any, Any],
        now: datetime,
    ) -> None:
        if not pending:
            return
        items, vectors = collections
        texts = list(dict.fromkeys(text for put in pending for _, text in put.texts))
        vectors_by_text: Dict[str, Sequence[float]] = {}
        if texts:
            vectors_by_text = self._checked_vectors(
                texts, self._embeddings.embed_documents(texts)
            )

        writer = _BatchWriter(self.client)
        for put in pending:
            keep = 0
            if put.op.value is None:
                writer.add("delete", items.document(put.item_id))
            else:
                keep = len(put.texts)
                for kind, ref, data in self._put_writes(
                    put, vectors_by_text, collections, now
                ):
                    writer.add(kind, ref, data)
            if self._embeddings is not None:
                leftover = self._leftover_vectors_query(vectors, put.item_id, keep)
                for snapshot in list(leftover.stream()):
                    writer.add("delete", snapshot.reference)
        writer.flush()

    def sweep_ttl(self) -> int:
        """Delete the items that have expired, with their vectors.

        An item that is read or written again while the sweep runs has a new
        expiry, and is left alone.

        A Firestore TTL policy on the `expires_at` field of both collections
        does the same without a call, within about a day of the expiry.

        Returns:
            The number of items deleted.
        """
        items, vectors = self._collections(self.client)
        expired = FieldFilter("expires_at", "<=", _utcnow())
        deleted = self._sweep_sync(items.where(filter=expired))
        self._sweep_sync(vectors.where(filter=expired))
        return deleted

    def _sweep_sync(self, expired: Any) -> int:
        """Delete the documents of a query, a page at a time; returns how many."""
        deleted = 0
        while True:
            page = list(expired.select([_NAME]).limit(WRITE_BATCH_SIZE).stream())
            removed = self._delete_unchanged_sync(page)
            deleted += removed
            if len(page) < WRITE_BATCH_SIZE or not removed:
                return deleted

    def _delete_unchanged_sync(self, snapshots: Sequence[Any]) -> int:
        """Delete documents that were not written since they were read."""
        while snapshots:
            try:
                _delete_if_unchanged(self.client, snapshots).commit()
                return len(snapshots)
            except _WRITE_REJECTED:
                refs = [snapshot.reference for snapshot in snapshots]
                unchanged = _unchanged(snapshots, self._update_times_sync(refs))
                if len(unchanged) == len(snapshots):
                    raise
                snapshots = unchanged
        return 0

    # ------------------------------------------------------------------
    # Asynchronous
    # ------------------------------------------------------------------

    def _use_sync_in_thread(self) -> bool:
        """Whether async methods should delegate to the sync client."""
        return self._has_sync_client and not self._has_async_client

    async def abatch(self, ops: Iterable[Op]) -> List[Result]:
        """Run a batch of operations; see `batch`."""
        if self._use_sync_in_thread():
            return await asyncio.to_thread(self.batch, list(ops))

        checked = self._checked(ops)
        pending = self._pending_puts(checked)
        collections = self._collections(self.async_client)
        items, vectors = collections
        now = _utcnow()
        results: List[Result] = [None] * len(checked)
        read: Dict[str, Any] = {}

        gets = [(i, op) for i, op in enumerate(checked) if isinstance(op, GetOp)]
        if gets:
            ids = {_item_id(get.namespace, get.key) for _, get in gets}
            refs = [items.document(item_id) for item_id in sorted(ids)]
            fetched = {snap.id: snap async for snap in self.async_client.get_all(refs)}
            for i, get in gets:
                snapshot = fetched[_item_id(get.namespace, get.key)]
                results[i] = self._got(snapshot, get, now, read)

        for i, op in enumerate(checked):
            if isinstance(op, SearchOp):
                found = await self._search_async(op, collections, now)
                results[i] = [_search_item(snap, score) for snap, score in found]
                if op.refresh_ttl:
                    read.update({snap.id: snap for snap, _ in found})
            elif isinstance(op, ListNamespacesOp):
                results[i] = await self._list_namespaces_async(op, items, now)

        await self._refresh_async(list(read.values()), vectors, now)
        await self._put_async(pending, collections, now)
        return results

    async def _search_async(
        self, op: SearchOp, collections: Tuple[Any, Any], now: datetime
    ) -> List[Tuple[Any, Optional[float]]]:
        if op.limit <= 0:
            return []
        if op.query and self._embeddings is not None:
            embedding = self._checked_query_vector(
                await self._embeddings.aembed_query(op.query)
            )
            return cast(
                List[Tuple[Any, Optional[float]]],
                await self._nearest_async(op, embedding, collections, now),
            )
        found = await self._scan_async(op, collections[0], now)
        return [(snap, None) for snap in found]

    async def _scan_async(self, op: SearchOp, items: Any, now: datetime) -> List[Any]:
        """Items under a namespace prefix, in ID order."""
        start, end = _subtree_range(op.namespace_prefix)
        if not op.filter and not self._omit_expired:
            query = _id_range_query(items, start, end)
            query = query.offset(op.offset).limit(op.limit)
            return [snapshot async for snapshot in query.stream()]

        found: List[Any] = []
        skipped = 0
        after_start = False
        while True:
            query = _id_range_query(items, start, end, after_start)
            page = [snap async for snap in query.limit(SCAN_PAGE_SIZE).stream()]
            for snapshot in page:
                if not _visible(snapshot, op, now, self._omit_expired):
                    continue
                if skipped < op.offset:
                    skipped += 1
                    continue
                found.append(snapshot)
                if len(found) == op.limit:
                    return found
            if len(page) < SCAN_PAGE_SIZE:
                return found
            start, after_start = page[-1].id, True

    async def _nearest_async(
        self,
        op: SearchOp,
        embedding: Sequence[float],
        collections: Tuple[Any, Any],
        now: datetime,
    ) -> List[Tuple[Any, float]]:
        """Items under a namespace prefix, nearest to an embedding first."""
        items, vectors = collections
        wanted = op.offset + op.limit
        k = _neighbor_count(wanted)
        snapshots: Dict[str, Any] = {}
        while True:
            query = _nearest_query(vectors, op.namespace_prefix, embedding, k)
            hits = [_hit(snapshot) async for snapshot in query.stream()]
            unread = sorted({hit.item_id for hit in hits} - set(snapshots))
            if unread:
                refs = [items.document(item_id) for item_id in unread]
                async for snap in self.async_client.get_all(refs):
                    snapshots[snap.id] = snap
            ranked = _rank(hits, snapshots, op, now, self._omit_expired)
            if len(ranked) >= wanted or len(hits) < k or k >= MAX_NEAREST_NEIGHBORS:
                return ranked[op.offset : wanted]
            k = min(MAX_NEAREST_NEIGHBORS, k * _NEIGHBOR_FACTOR)

    async def _list_namespaces_async(
        self, op: ListNamespacesOp, items: Any, now: datetime
    ) -> List[Tuple[str, ...]]:
        scan = _NamespaceScan(op, now, self._omit_expired)
        while not scan.done:
            query = _id_range_query(items, scan.start, scan.end, scan.after_start)
            page = query.select(["namespace", "expires_at"]).limit(NAMESPACE_PAGE_SIZE)
            scan.add_page([snapshot async for snapshot in page.stream()])
        return scan.result

    async def _refresh_async(
        self, snapshots: Sequence[Any], vectors: Any, now: datetime
    ) -> None:
        """Push back the expiry of items that were read and have a TTL."""
        groups = [
            _refresh_writes(snapshot, vectors, now)
            for snapshot in snapshots
            if (snapshot.to_dict() or {}).get("ttl_minutes") is not None
        ]
        while groups:
            writer = _AsyncBatchWriter(self.async_client)
            try:
                for group in groups:
                    for kind, ref, data in group:
                        await writer.add(kind, ref, data)
                await writer.flush()
                return
            except _WRITE_REJECTED:
                refs = [ref for group in groups for _, ref, _ in group]
                existing = set(await self._update_times_async(refs))
                remaining = _existing_refreshes(groups, existing)
                if sum(map(len, remaining)) == len(refs):
                    raise
                groups = remaining

    async def _update_times_async(self, refs: Sequence[Any]) -> Dict[str, Any]:
        """When each document was last written, by path; only those that exist."""
        found = self.async_client.get_all(refs, field_paths=["expires_at"])
        return {
            snap.reference.path: snap.update_time async for snap in found if snap.exists
        }

    async def _put_async(
        self,
        pending: Sequence[_PendingPut],
        collections: Tuple[Any, Any],
        now: datetime,
    ) -> None:
        if not pending:
            return
        items, vectors = collections
        texts = list(dict.fromkeys(text for put in pending for _, text in put.texts))
        vectors_by_text: Dict[str, Sequence[float]] = {}
        if texts:
            vectors_by_text = self._checked_vectors(
                texts, await self._embeddings.aembed_documents(texts)
            )

        writer = _AsyncBatchWriter(self.async_client)
        for put in pending:
            keep = 0
            if put.op.value is None:
                await writer.add("delete", items.document(put.item_id))
            else:
                keep = len(put.texts)
                for kind, ref, data in self._put_writes(
                    put, vectors_by_text, collections, now
                ):
                    await writer.add(kind, ref, data)
            if self._embeddings is not None:
                leftover = self._leftover_vectors_query(vectors, put.item_id, keep)
                for snapshot in [snap async for snap in leftover.stream()]:
                    await writer.add("delete", snapshot.reference)
        await writer.flush()

    async def asweep_ttl(self) -> int:
        """Delete the items that have expired; see `sweep_ttl`."""
        if self._use_sync_in_thread():
            return await asyncio.to_thread(self.sweep_ttl)

        items, vectors = self._collections(self.async_client)
        expired = FieldFilter("expires_at", "<=", _utcnow())
        deleted = await self._sweep_async(items.where(filter=expired))
        await self._sweep_async(vectors.where(filter=expired))
        return deleted

    async def _sweep_async(self, expired: Any) -> int:
        """Delete the documents of a query, a page at a time; returns how many."""
        deleted = 0
        while True:
            query = expired.select([_NAME]).limit(WRITE_BATCH_SIZE)
            page = [snapshot async for snapshot in query.stream()]
            removed = await self._delete_unchanged_async(page)
            deleted += removed
            if len(page) < WRITE_BATCH_SIZE or not removed:
                return deleted

    async def _delete_unchanged_async(self, snapshots: Sequence[Any]) -> int:
        """Delete documents that were not written since they were read."""
        while snapshots:
            try:
                await _delete_if_unchanged(self.async_client, snapshots).commit()
                return len(snapshots)
            except _WRITE_REJECTED:
                refs = [snapshot.reference for snapshot in snapshots]
                unchanged = _unchanged(snapshots, await self._update_times_async(refs))
                if len(unchanged) == len(snapshots):
                    raise
                snapshots = unchanged
        return 0
