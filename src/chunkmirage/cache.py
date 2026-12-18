"""Byte-bounded LRU cache for numpy chunks (and encoded bytes)."""

from __future__ import annotations

import contextvars
import logging
import threading
from collections import OrderedDict
from collections.abc import Callable, Hashable
from typing import Generic, TypeVar

import numpy as np

T = TypeVar("T")
log = logging.getLogger(__name__)
# whether this computation runs under a chunk that holds one of a DiskCache's turns: what it
# reads is computed without waiting for another (the turns would all be held by chunks
# waiting for their inputs). Copied to the threads a read's chunks are gathered on.
_has_turn: contextvars.ContextVar[bool] = contextvars.ContextVar("chunkmirage_disk_turn", default=False)


def _nbytes(value) -> int:
    if isinstance(value, np.ndarray):
        return int(value.nbytes)
    if isinstance(value, (bytes, bytearray, memoryview)):
        return len(value)
    return 1


class LRUCache(Generic[T]):
    """Thread-safe LRU keyed by any hashable, bounded by total bytes.

    A single shared instance is normally used for every pipeline stage; keys embed the
    stage hash so that changing a parameter downstream never evicts upstream entries
    except through normal LRU pressure.
    """

    def __init__(self, max_bytes: int = 2 * 1024**3, disk: DiskCache | None = None):
        self.max_bytes = int(max_bytes)
        #: where the stages worth keeping are kept between runs and shared between processes
        self.disk = disk
        self._data: OrderedDict[Hashable, T] = OrderedDict()
        self._bytes = 0
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    def get(self, key: Hashable) -> T | None:
        with self._lock:
            try:
                value = self._data.pop(key)
            except KeyError:
                self.misses += 1
                return None
            self._data[key] = value
            self.hits += 1
            return value

    def __contains__(self, key: Hashable) -> bool:
        """Whether ``key`` is held, without counting a hit or making it recently used."""
        with self._lock:
            return key in self._data

    def put(self, key: Hashable, value: T) -> None:
        size = _nbytes(value)
        if size > self.max_bytes:
            return
        with self._lock:
            if key in self._data:
                self._bytes -= _nbytes(self._data.pop(key))
            self._data[key] = value
            self._bytes += size
            while self._bytes > self.max_bytes and self._data:
                _, evicted = self._data.popitem(last=False)
                self._bytes -= _nbytes(evicted)

    def invalidate(self, prefix: Hashable | None = None) -> int:
        """Drop entries; if ``prefix`` is given, only tuple keys starting with it."""
        with self._lock:
            if prefix is None:
                n = len(self._data)
                self._data.clear()
                self._bytes = 0
                return n
            doomed = [k for k in self._data if isinstance(k, tuple) and k[:1] == (prefix,)]
            for k in doomed:
                self._bytes -= _nbytes(self._data.pop(k))
            return len(doomed)

    @property
    def nbytes(self) -> int:
        return self._bytes

    def __len__(self) -> int:
        return len(self._data)

    def stats(self) -> dict:
        out = {
            "entries": len(self._data),
            "bytes": self._bytes,
            "max_bytes": self.max_bytes,
            "hits": self.hits,
            "misses": self.misses,
        }
        if self.disk is not None:
            out["disk"] = self.disk.stats()
        return out


class DiskCache:
    """What is slow to compute, kept in a folder that outlasts the process and that several
    processes, on one machine or many, read and write at once (``LRUCache.disk``).

    One file per entry, written whole or not at all (a temporary file, renamed), under a
    folder per stage: ``chunks/<digest of the stage's key>/<index>.npz``. ``compute`` makes
    an entry once among all the processes: whoever creates the entry's claim file first
    (``O_EXCL``) computes it, the others wait for the file. A claim older than ``stale``
    seconds is taken over, so a process that died holding one costs a wait, not the entry.
    ``remember`` does the same for one pickled object (a solve made when a dataset opens).

    Keys must mean the same in every process: a stage keyed by ``id()`` is never found again.
    ``max_bytes`` bounds the folder: the stage folders written longest ago go first
    (``evict``, run at start and now and then while writing).
    """

    def __init__(self, folder: str, max_bytes: int | None = None, stale: float = 120.0, at_once: int | None = None):
        import os

        self.folder = os.path.abspath(folder)
        self.max_bytes = max_bytes
        self.stale = float(stale)
        #: how many chunks this process claims at a time while others help it (``helped``),
        #: so the rest of what it is asked for stays unclaimed, for them. Few (2): a server
        #: that claimed as many as it has cores computed most of a view itself, slowly, and
        #: was too busy to tell its helpers what was wanted.
        self.at_once = int(at_once) if at_once else 2
        self._turns = threading.BoundedSemaphore(self.at_once)
        self._helped = float("-inf")
        self.read = self.written = self.waited = self.taken_over = 0
        self._made: set[str] = set()
        self._lock = threading.Lock()
        os.makedirs(self.folder, exist_ok=True)
        if max_bytes is not None:
            self.evict()

    # --- where things are ---------------------------------------------------------------
    def _chunk_path(self, key) -> str:
        import hashlib
        import os

        stage, index = key
        index = index if isinstance(index, tuple) else (index,)
        name = "_".join(str(int(i)) for i in index)
        return os.path.join(self.folder, "chunks", hashlib.sha1(str(stage).encode()).hexdigest()[:20], name + ".npz")

    def _object_path(self, name: str, key) -> str:
        import hashlib
        import os

        return os.path.join(self.folder, "objects", name, hashlib.sha1(repr(key).encode()).hexdigest()[:24] + ".pkl")

    # --- one file -----------------------------------------------------------------------
    @staticmethod
    def _load_array(path: str):
        with np.load(path) as f:
            return f["a"]

    @staticmethod
    def _dump_array(f, value) -> None:
        np.savez_compressed(f, a=value)

    @staticmethod
    def _load_object(path: str):
        import pickle

        with open(path, "rb") as f:
            return pickle.load(f)

    @staticmethod
    def _dump_object(f, value) -> None:
        import pickle

        pickle.dump(value, f, protocol=pickle.HIGHEST_PROTOCOL)

    def _read(self, path: str, load):
        try:
            value = load(path)
        except FileNotFoundError:
            return None
        except Exception as e:  # cut short by something other than us: made again, written over
            log.warning("cache file %s unreadable (%s)", path, e)
            return None
        self.read += 1
        return value

    def _write(self, path: str, dump, value) -> None:
        import os

        try:
            folder = os.path.dirname(path)
            if folder not in self._made:
                os.makedirs(folder, exist_ok=True)
                self._made.add(folder)
            tmp = f"{path}.{os.uname().nodename}.{os.getpid()}.{threading.get_ident()}.tmp"
            with open(tmp, "wb") as f:
                dump(f, value)
            os.replace(tmp, path)  # whole or not there
        except OSError as e:
            log.warning("could not write %s: %s", path, e)
            return
        with self._lock:
            self.written += 1
            due = self.max_bytes is not None and self.written % 256 == 0
        if due:
            self.evict()

    # --- claims -------------------------------------------------------------------------
    def _claim(self, path: str) -> bool:
        import os

        try:
            folder = os.path.dirname(path)
            if folder not in self._made:
                os.makedirs(folder, exist_ok=True)
                self._made.add(folder)
            fd = os.open(path + ".claim", os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            return False
        except OSError as e:  # a folder we cannot write: computed here, shared with no one
            log.warning("could not claim %s: %s", path, e)
            return True
        with os.fdopen(fd, "w") as f:
            f.write(f"{os.uname().nodename} {os.getpid()}\n")
        return True

    def _unclaim(self, path: str) -> None:
        import contextlib
        import os

        with contextlib.suppress(OSError):
            os.unlink(path + ".claim")

    def _wait(self, path: str, load):
        """The entry another process is making, once it is there; ``None`` if its claim went
        with nothing written (it failed) or grew stale (taken over: the claim is removed)."""
        import os
        import time

        self.waited += 1
        pause = 0.02
        while True:
            value = self._read(path, load)
            if value is not None:
                return value
            try:
                age = time.time() - os.stat(path + ".claim").st_mtime
            except OSError:
                return self._read(path, load)  # written just before the claim went, or not at all
            if age > self.stale:
                self.taken_over += 1
                self._unclaim(path)
                return None
            time.sleep(pause)
            pause = min(pause * 1.5, 0.25)

    def helped(self) -> None:
        """Said when another process asks what to compute (a worker asking a server): for
        the next few seconds this one claims ``at_once`` chunks at a time, not every chunk
        it is asked for, which would leave the others nothing but to wait for it."""
        import time

        self._helped = time.monotonic()

    def _in_turn(self, path: str, load, attempt):
        """``attempt()`` once one of ``at_once`` turns is free, or the entry itself if some
        other process writes it first."""
        if _has_turn.get():  # an input of a chunk that has a turn
            return attempt()
        while not self._turns.acquire(timeout=0.2):
            value = self._read(path, load)
            if value is not None:
                return value
        token = _has_turn.set(True)
        try:
            return attempt()
        finally:
            _has_turn.reset(token)
            self._turns.release()

    def _make(self, path: str, load, dump, make, run):
        import time

        def attempt():
            value = self._read(path, load)
            if value is not None:
                return value
            if not self._claim(path):
                return None  # another process has it: waited for outside ``run``
            try:
                value = self._read(path, load)  # written between the read and the claim
                if value is None:
                    value = make()
                    self._write(path, dump, value)
                return value
            finally:
                self._unclaim(path)

        while True:
            if run is not None:
                value = run(attempt)
            elif time.monotonic() - self._helped < 5.0:
                value = self._in_turn(path, load, attempt)
            else:
                value = attempt()
            if value is None:
                value = self._wait(path, load)
            if value is not None:
                return value

    # --- what the rest calls --------------------------------------------------------------
    def get(self, key):
        """The chunk kept for ``key`` (``(stage key, index)``), or ``None``."""
        return self._read(self._chunk_path(key), self._load_array)

    def __contains__(self, key) -> bool:
        import os

        return os.path.exists(self._chunk_path(key))

    def has_or_claimed(self, key) -> bool:
        """Whether ``key``'s chunk is kept, or some process has claimed it and is making it."""
        import os

        path = self._chunk_path(key)
        return os.path.exists(path) or os.path.exists(path + ".claim")

    def put(self, key, value: np.ndarray) -> None:
        self._write(self._chunk_path(key), self._dump_array, value)

    def compute(self, key, make: Callable[[], np.ndarray], run: Callable | None = None) -> np.ndarray:
        """The chunk for ``key``: read if kept, else made by ``make`` in whichever process
        claims it first and kept, the others waiting for it. ``run(fn)``, if given, is how the
        claimed part is run (in a queue's slot): the wait for another process is outside it."""
        return self._make(self._chunk_path(key), self._load_array, self._dump_array, make, run)

    def remember(self, name: str, key, make: Callable[[], T]) -> T:
        """One picklable object by ``name`` and ``key``, made once among the processes sharing
        the folder: what a dataset solves when it opens, so that every process serves the
        same solve. Unpickled as written, so the folder must be one you trust."""
        return self._make(self._object_path(name, key), self._load_object, self._dump_object, make, None)

    def take(self, task) -> bool:
        """Whether this process took ``task`` (anything with a ``repr`` that means the same
        in every process), which no other has now: workers taking different chunks of one
        list. ``give_back`` when done; a task held longer than ``stale`` seconds is taken over."""
        import hashlib
        import os
        import time

        path = os.path.join(self.folder, "tasks", hashlib.sha1(repr(task).encode()).hexdigest()[:24])
        if self._claim(path):
            return True
        try:
            if time.time() - os.stat(path + ".claim").st_mtime > self.stale:
                self._unclaim(path)
                return self._claim(path)
        except OSError:
            return self._claim(path)  # given back meanwhile
        return False

    def give_back(self, task) -> None:
        import hashlib
        import os

        self._unclaim(os.path.join(self.folder, "tasks", hashlib.sha1(repr(task).encode()).hexdigest()[:24]))

    def evict(self) -> int:
        """Stage folders removed, longest unwritten first, until the chunks fit ``max_bytes``."""
        import os
        import shutil

        if self.max_bytes is None or not self._claim(os.path.join(self.folder, "evict")):
            return 0
        try:
            root = os.path.join(self.folder, "chunks")
            stages = []
            try:
                for d in os.scandir(root):
                    size = sum(f.stat().st_size for f in os.scandir(d.path))
                    stages.append((d.stat().st_mtime, size, d.path))
            except OSError:
                return 0
            total = sum(s[1] for s in stages)
            removed = 0
            for _, size, path in sorted(stages):
                if total <= self.max_bytes:
                    break
                shutil.rmtree(path, ignore_errors=True)
                self._made.discard(path)
                total -= size
                removed += 1
            return removed
        finally:
            self._unclaim(os.path.join(self.folder, "evict"))

    def stats(self) -> dict:
        return {"folder": self.folder, "read": self.read, "written": self.written, "waited": self.waited,
                "taken_over": self.taken_over}
