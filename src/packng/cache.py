"""Generic byte-budgeted LRU cache shared across PackNG components."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable
from typing import Generic, TypeVar

K = TypeVar("K")
V = TypeVar("V")


class ByteLRU(Generic[K, V]):
    """In-memory LRU cache bounded by total tracked payload bytes.

    Not internally synchronized; callers sharing an instance across threads must
    guard access with their own lock so multi-step cache operations stay atomic.
    """

    def __init__(self, max_bytes: int) -> None:
        """Initialize an empty LRU cache with a positive byte budget.

        Args:
            max_bytes: Maximum combined tracked bytes before evicting LRU entries.

        Raises:
            ValueError: If max_bytes is less than 1.
        """
        if max_bytes < 1:
            raise ValueError(f"max_bytes must be >= 1, got {max_bytes}")
        self._max_bytes: int = max_bytes
        self._current_bytes: int = 0
        self._entries: OrderedDict[K, tuple[V, int]] = OrderedDict()

    @property
    def max_bytes(self) -> int:
        """Return configured maximum byte budget."""
        return self._max_bytes

    @property
    def current_bytes(self) -> int:
        """Return currently tracked byte usage across all cached entries."""
        return self._current_bytes

    def __len__(self) -> int:
        """Return number of cached entries."""
        return len(self._entries)

    def __contains__(self, key: K) -> bool:
        """Return True if key is present without altering recency order."""
        return key in self._entries

    def __getitem__(self, key: K) -> V:
        """Return cached value for key without altering recency order."""
        return self._entries[key][0]

    def get(self, key: K) -> V | None:
        """Look up key, promote it to MRU if present, and return its value."""
        item = self._entries.get(key)
        if item is None:
            return None
        self._entries.move_to_end(key)
        return item[0]

    def peek(self, key: K) -> V | None:
        """Look up key without altering recency order."""
        item = self._entries.get(key)
        return item[0] if item is not None else None

    def touch(self, key: K) -> None:
        """Promote key to MRU if present."""
        if key in self._entries:
            self._entries.move_to_end(key)

    def put(self, key: K, value: V, item_bytes: int) -> None:
        """Insert or replace key, evicting oldest entries until within max_bytes.

        Args:
            key: Cache key.
            value: Value to store.
            item_bytes: Non-negative byte size attributed to value.
        """
        size = max(0, int(item_bytes))
        existing = self._entries.pop(key, None)
        if existing is not None:
            self._current_bytes -= existing[1]
        while self._entries and self._current_bytes + size > self._max_bytes:
            _, (_, evicted_bytes) = self._entries.popitem(last=False)
            self._current_bytes -= evicted_bytes
        self._entries[key] = (value, size)
        self._current_bytes += size

    def pop(self, key: K) -> V | None:
        """Remove and return value for key if present, else None."""
        existing = self._entries.pop(key, None)
        if existing is None:
            return None
        self._current_bytes -= existing[1]
        return existing[0]

    def keys_snapshot(self) -> list[K]:
        """Return a snapshot list of cached keys in LRU-to-MRU order."""
        return list(self._entries.keys())

    def remove_where(self, predicate: Callable[[K], bool]) -> int:
        """Remove all entries whose key satisfies predicate and return count removed."""
        victims = [key for key in self._entries if predicate(key)]
        for key in victims:
            _, evicted_bytes = self._entries.pop(key)
            self._current_bytes -= evicted_bytes
        return len(victims)

    def clear(self) -> None:
        """Remove all entries and reset tracked bytes to zero."""
        self._entries.clear()
        self._current_bytes = 0
