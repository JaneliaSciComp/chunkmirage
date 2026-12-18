"""More processes computing one server's chunks, on this machine or others.

Nothing is routed. Every process is a whole server's worth of pipeline, and what they share
is the cache's folder (``cache.DiskCache``): a kept stage's chunk is computed by whichever
process claims it first and read by the rest. A worker (``work``) asks the server it helps
what its clients asked for lately (``GET /api/wanted``, ``Wanted``), builds the same datasets
from the specs sent with it, and computes those chunks and the ones around them; what it
computes lands in the folder, where the server finds it. With no worker the server computes
everything itself, as it does without a folder; a worker that starts late, or stops, changes
only how fast the folder fills.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import logging
import os
import threading
import time
import urllib.request
from collections import deque
from concurrent.futures import ThreadPoolExecutor

log = logging.getLogger(__name__)


class Wanted:
    """The chunks a server's clients asked for in the last ``seconds``, newest first."""

    def __init__(self, seconds: float = 20.0, most: int = 4096):
        self.seconds = seconds
        self._asked: deque[tuple[float, str, int, tuple[int, ...]]] = deque(maxlen=most)
        self._lock = threading.Lock()

    def add(self, name: str, level: int, index) -> None:
        with self._lock:
            self._asked.append((time.monotonic(), name, int(level), tuple(int(i) for i in index)))

    def recent(self) -> list[tuple[str, int, tuple[int, ...]]]:
        now = time.monotonic()
        with self._lock:
            while self._asked and now - self._asked[0][0] > self.seconds:
                self._asked.popleft()
            asked = list(self._asked)
        seen, out = set(), []
        for _, *chunk in reversed(asked):
            chunk = tuple(chunk)
            if chunk not in seen:
                seen.add(chunk)
                out.append(chunk)
        return out


def around(chunks: list[tuple[int, ...]], grid: tuple[int, ...], ahead: int) -> list[tuple[int, tuple[int, ...]]]:
    """``(distance, index)`` for ``chunks`` (distance 0) and those up to ``ahead`` chunks from
    one of them along the axes ``chunks`` spread over: a view of one plane asks for chunks
    along two axes, and what it asks for next lies along those, not through the plane."""
    if not chunks:
        return []
    n = len(grid)
    spread = [len({c[a] for c in chunks}) > 1 for a in range(n)]
    steps = [range(-ahead, ahead + 1) if s else (0,) for s in spread]
    best: dict[tuple[int, ...], int] = {}
    for c in chunks:
        for d in itertools.product(*steps):
            i = tuple(a + b for a, b in zip(c, d))
            if all(0 <= v < g for v, g in zip(i, grid)):
                dist = max(abs(v) for v in d)
                if dist < best.get(i, ahead + 1):
                    best[i] = dist
    return sorted((d, i) for i, d in best.items())


def work(
    url: str,
    registry,
    *,
    threads: int = 8,
    ahead: int = 2,
    poll: float = 0.3,
    token: str | None = None,
    stop: threading.Event | None = None,
) -> None:
    """Help the server at ``url``: keep ``registry`` (a ``DatasetRegistry`` whose cache has
    the folder the server's has) holding the server's datasets, and compute what its clients
    asked for lately, ``threads`` chunks at a time, and, while none of those is left, up to
    ``ahead`` chunks around them on the threads that are idle; with none of those left
    either, what the datasets' sources offer to prepare (``MultiscaleSource.prepare``). Runs until ``stop`` is set.

    A dataset whose digest here is not the server's is left alone: its keys differ, so
    nothing computed here would be found there (a solve that was not shared, another
    version of the code)."""
    from chunkmirage import demand

    demand.one_blas_thread()  # as a server does: the threads below are the parallelism
    me = f"{os.uname().nodename}:{os.getpid()}"
    stop = stop or threading.Event()
    held: dict[str, str] = {}  # name -> the spec (as JSON) built here
    agree: dict[str, bool] = {}
    busy: dict = {}  # key -> its distance from what was asked for (0: asked for)
    done: deque = deque(maxlen=20000)
    done_set: set = set()
    lock = threading.Lock()
    pool = ThreadPoolExecutor(threads, thread_name_prefix="chunkmirage-work")
    computed = failed = prepared = 0
    left: dict[str, tuple] = {}  # name -> (its pipeline, what its source offers to prepare, not yet looked at)
    took: list[float] = []  # seconds each chunk took, since the last report
    last_report = last_ready = time.monotonic()
    said = 0

    def fetch() -> dict:
        req = urllib.request.Request(url.rstrip("/") + "/api/wanted")
        if token:
            req.add_header("Authorization", f"Bearer {token}")
        with urllib.request.urlopen(req, timeout=10) as r:
            return json.load(r)

    def sync(datasets: list[dict]) -> None:
        names = {d["name"] for d in datasets}
        for name in [n for n in held if n not in names]:
            registry.remove(name)
            held.pop(name), agree.pop(name, None)
        pending = [d for d in datasets if held.get(d["name"]) != json.dumps(d["spec"], sort_keys=True)]
        while pending:  # one built on another is added after it, whatever order they came in
            left = []
            for d in pending:
                try:
                    registry.add(d["name"], d["spec"])
                    held[d["name"]] = json.dumps(d["spec"], sort_keys=True)
                    log.info("worker %s: built %s", me, d["name"])
                except Exception as e:  # noqa: BLE001
                    left.append((d, e))
            if len(left) == len(pending):
                for d, e in left:
                    log.warning("worker %s: could not build %s: %s", me, d["name"], e)
                break
            pending = [d for d, _ in left]
        for d in datasets:
            p = registry.get(d["name"])
            same = p is not None and d["name"] in held and p.digest() == d["digest"]
            if agree.get(d["name"]) != same and d["name"] in held:
                agree[d["name"]] = same
                if not same:
                    log.warning("worker %s: %s differs from the server's (digest %s, theirs %s): left alone",
                                me, d["name"], p.digest() if p else None, d["digest"])

    def one(key, p, level, index) -> None:
        nonlocal computed, failed
        t = time.monotonic()
        disk = registry.cache.disk
        mine = disk is None or disk.take(key)  # else another worker has this chunk now
        try:
            if mine:
                p.chunk(level, index)
                computed += 1
                took.append(time.monotonic() - t)
        except Exception as e:  # noqa: BLE001
            failed += 1
            log.warning("worker %s: %s level %d chunk %s failed: %s", me, key[0], level, index, e)
        finally:
            if mine and disk is not None:
                disk.give_back(key)
            with lock:
                busy.pop(key, None)
                if len(done) == done.maxlen:
                    done_set.discard(done[0])
                done.append(key)
                done_set.add(key)

    def ready(key, make) -> None:
        nonlocal prepared, failed
        try:
            make()
            prepared += 1
        except Exception as e:  # noqa: BLE001
            failed += 1
            log.warning("worker %s: preparing %s failed: %s", me, key, e)
        finally:
            with lock:
                busy.pop(key, None)

    def prepare() -> list:
        """What the datasets' sources can make ready before it is asked for and nobody has
        made or is making, as many as there are idle threads for."""
        disk = registry.cache.disk
        room = threads - max(threads // 4, 1) - len(busy)
        out = []
        for name in [n for n in held if agree.get(n)] if disk is not None else []:
            p = registry.get(name)
            offer = getattr(getattr(p, "source", None), "prepare", None)
            if offer is None:
                continue
            if left.get(name, (None,))[0] is not p:  # built again since: its list is another
                left[name] = (p, sorted(offer(), key=lambda t: order(t[0]), reverse=True))
                log.info("worker %s: %s has %d things to prepare", me, name, len(left[name][1]))
            tasks = left[name][1]
            while tasks and len(out) < room:
                key, make = tasks.pop()
                if key not in busy and not disk.has_or_claimed(key):
                    out.append((key, make))
        return out

    def order(key) -> str:  # each worker takes the chunks of one distance in an order of its own
        return hashlib.sha1(f"{me}{key}".encode()).hexdigest()

    while not stop.is_set():
        t_fetch = time.monotonic()
        try:
            wanted = fetch()
        except Exception as e:  # noqa: BLE001  (the server restarting, or gone: asked again)
            log.debug("worker %s: %s", me, e)
            stop.wait(2.0)
            continue
        sync(wanted["datasets"])
        groups: dict[tuple[str, int], list[tuple[int, ...]]] = {}
        for name, level, index in wanted["chunks"]:
            groups.setdefault((name, level), []).append(tuple(index))
        todo = []
        for (name, level), chunks in groups.items():
            p = registry.get(name)
            if p is None or not agree.get(name) or level >= len(p.levels):
                continue
            src = p.levels[level]
            for dist, index in around(chunks, src.info.chunk_grid, ahead):
                key = (name, p.digest(), level, index)
                if key in busy or key in done_set or src.in_cache(index) or src.elsewhere(index):
                    continue
                todo.append((dist, order(key), key, p, level, index))
        todo.sort(key=lambda t: t[:2])
        with lock:
            # asked-for chunks queue two deep. The ones around them fill what is idle, never
            # queued and never on every thread, so a chunk asked for next starts at once
            asked = [t for t in todo if t[0] == 0]
            taken = asked[: max(2 * threads - len(busy), 0)]
            if not asked and not any(d == 0 for d in busy.values()):
                taken = todo[: max(threads - max(threads // 4, 1) - len(busy), 0)]
            for dist, _, key, p, level, index in taken:
                busy[key] = dist
                pool.submit(one, key, p, level, index)
            if not todo and not any(d == 0 for d in busy.values()):  # nothing asked for, or around it
                for key, make in prepare():
                    busy[key] = 1
                    pool.submit(ready, key, make)
        if taken:
            log.info("worker %s: took %d chunks (%d asked for, %d around; %d more to do), asked in %.2f s",
                     me, len(taken), sum(t[0] == 0 for t in taken), sum(t[0] > 0 for t in taken),
                     len(todo) - len(taken), time.monotonic() - t_fetch)
        if time.monotonic() - last_report > 10 and took:
            done_now, took[:] = list(took), []
            log.info("worker %s: %d chunks computed (%d failed) in all; the last %d took %.1f s each, %.1f s at most",
                     me, computed, failed, len(done_now), sum(done_now) / len(done_now), max(done_now))
            last_report = time.monotonic()
        if prepared != said:
            if time.monotonic() - last_ready > 10:
                log.info("worker %s: %d prepared in all", me, prepared)
                said, last_ready = prepared, time.monotonic()
        stop.wait(poll)
    pool.shutdown(wait=False, cancel_futures=True)
