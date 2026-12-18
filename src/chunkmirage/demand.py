"""Expensive work done because a client asked for it, in the order clients want it, and
dropped when no client waits for it any more.

A request holds a :class:`Claim` on the work it needs (the server sets one per chunk request,
as :data:`current_claim`, and cancels it when the client disconnects). Expensive work goes
through a :class:`Queue`: a few jobs run at once; among those waiting, the finest level goes
first (a client asking for one place at two levels, as a viewer does to show a coarse
placeholder while the fine chunk computes, wants the finer), then the one whose request
arrived first: a request takes its place in line when it arrives (its claim's ``seq``),
not when its job reaches the queue, so jobs whose inputs took different times to read
still run in the order clients asked for them. A waiting job whose every claim is
cancelled is dropped without running, and whoever waits on it gets :class:`Cancelled`; one
already running finishes, and its result is kept, unless it asks :func:`cancelled` between
steps of its own and gives up (a long op over many blocks). Work asked for outside a request (from
Python, with no claim) is never dropped. The server bounds how many requests compute at once
with :class:`Slots`, and a request waiting on a queue's work gives its slot up meanwhile, so
cheap requests never wait behind expensive ones. A read that needs many chunks computes
them at once on a pool of a thread per core (:func:`gather`), on behalf of its request. The
browser engine's ``web/engine/src/demand.ts`` keeps the same rules for its expensive work.
"""

from __future__ import annotations

import contextlib
import contextvars
import itertools
import os
import sys
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar
from typing import Any, TypeVar

T = TypeVar("T")


class Cancelled(Exception):
    """No request wants this work any more."""


#: one sequence for requests' arrivals and for work asked for with no request, so they compare
_arrivals = itertools.count()


class Claim:
    """A request's hold on the work it needs, cancelled when its client stops waiting.
    ``seq`` is its place in line, taken when the request arrives."""

    def __init__(self):
        self.seq = next(_arrivals)
        self.cancelled = False
        self._hooks: list[Callable[[], None]] = []
        self._lock = threading.Lock()

    def on_cancel(self, hook: Callable[[], None]) -> None:
        with self._lock:
            if not self.cancelled:
                self._hooks.append(hook)
                return
        hook()

    def forget(self, hook: Callable[[], None]) -> None:
        """Drop ``hook``: the work it was to give up on has ended."""
        with self._lock:
            if hook in self._hooks:
                self._hooks.remove(hook)

    def cancel(self) -> None:
        with self._lock:
            if self.cancelled:
                return
            self.cancelled = True
            hooks, self._hooks = self._hooks, []
        for hook in hooks:
            hook()


current_claim: ContextVar[Claim | None] = ContextVar("chunkmirage_claim", default=None)
_current_job: ContextVar[_Job | None] = ContextVar("chunkmirage_job", default=None)


def cancelled() -> bool:
    """Whether no one waits any more for the work this thread is doing: every request
    waiting on the queued job it runs has been given up on (or, outside a queue, its own
    request). Never for work asked for outside a request. A long op asks between steps of
    its own and raises :class:`Cancelled` to stop: nothing it made is kept, and whoever asks
    for it again computes it anew."""
    job = _current_job.get()
    if job is not None:
        return not job.kept and not job.claims
    claim = current_claim.get()
    return claim is not None and claim.cancelled


class Slots:
    """At most ``n`` requests computing at once, each in its own thread, which bounds the
    memory and CPU chunk work takes. A request waiting on a queue's work gives its slot up
    meanwhile (its thread only waits), so requests that need nothing expensive are never held
    up behind ones that do."""

    def __init__(self, n: int):
        self.n = n
        self._sem = threading.Semaphore(n)
        self._lock = threading.Lock()
        self.computing = 0
        self.waiting = 0  # on queued work, their slot given up

    def _count(self, attr: str, d: int) -> None:
        with self._lock:
            setattr(self, attr, getattr(self, attr) + d)

    @contextlib.contextmanager
    def held(self):
        self._sem.acquire()
        self._count("computing", 1)
        try:
            yield
        finally:
            self._count("computing", -1)
            self._sem.release()

    @contextlib.contextmanager
    def given_up(self):
        self._count("computing", -1)
        self._count("waiting", 1)
        self._sem.release()
        try:
            yield
        finally:
            self._sem.acquire()
            self._count("waiting", -1)
            self._count("computing", 1)

    def stats(self) -> dict:
        return {
            "computing": self.computing,
            "waiting on queued work": self.waiting,
            "slots": self.n,
        }


current_slots: ContextVar[Slots | None] = ContextVar("chunkmirage_slots", default=None)


def claimed(claim: Claim, fn: Callable[..., Any], *args, slots: Slots | None = None) -> Any:
    """``fn(*args)`` for a request holding ``claim``, in one of ``slots`` (run in a server
    thread); a request given up on before its turn comes costs nothing."""
    with slots.held() if slots is not None else contextlib.nullcontext():
        if claim.cancelled:
            raise Cancelled
        tokens = current_claim.set(claim), current_slots.set(slots)
        try:
            return fn(*args)
        finally:
            current_slots.reset(tokens[1])
            current_claim.reset(tokens[0])


def _waiting():
    """While a request's thread waits on queued work, its slot is free for others."""
    slots = current_slots.get()
    return slots.given_up() if slots is not None else contextlib.nullcontext()


def _cores() -> int:
    try:
        return len(os.sched_getaffinity(0))  # what the process may use (a cluster job's share)
    except AttributeError:
        return os.cpu_count() or 1


_gather_threads = max(4, _cores())
_pool: ThreadPoolExecutor | None = None
_pool_lock = threading.Lock()


_blas_limited = False


def one_blas_thread() -> None:
    """Keep the process's BLAS to one thread per call, once: a process that computes chunks
    on many threads has its parallelism there, and the threads BLAS starts for a product in
    each of them fight them (a three-field ``warp://`` read took ten times as long)."""
    global _blas_limited
    if not _blas_limited:
        from threadpoolctl import threadpool_limits

        threadpool_limits(1, user_api="blas")
        _blas_limited = True


def set_gather_threads(n: int) -> None:
    """How many threads :func:`gather` computes on (default a thread per core, at least 4);
    1 computes everything in the thread that asks."""
    global _gather_threads, _pool
    with _pool_lock:
        _gather_threads, old, _pool = max(1, int(n)), _pool, None
    if old is not None:
        old.shutdown(wait=False)


def _unslotted(fn: Callable[[], T]) -> T:
    current_slots.set(None)  # in this task's copy of the context: the request keeps its slot
    return fn()


def gather(fns: Iterable[Callable[[], T]]) -> list[T]:
    """Each of ``fns`` called, at once on a pool of threads, and their results in order: the
    chunks a read needs, which are computed one after another otherwise, so a request's
    whole chain of inputs ran in its one thread. Each runs on behalf of the caller's request
    (its claim, so queued work is still shared and dropped), and the caller gives its slot up
    while it waits. The caller runs the first itself, and any the pool has not started by
    the time it wants it, so a thread only ever waits on work that is running: inputs
    gathered in turn by the pool's threads cannot deadlock, however deep the chain and
    however few the threads. In the browser (no threads) they run one after another."""
    fns = list(fns)
    if len(fns) < 2 or _gather_threads < 2 or sys.platform == "emscripten":
        return [fn() for fn in fns]
    with _pool_lock:
        global _pool
        if _pool is None:
            _pool = ThreadPoolExecutor(_gather_threads, thread_name_prefix="chunkmirage-gather")
        pool = _pool
    # each in its own copy of the caller's context: a context runs in one thread at a time
    futures = [pool.submit(contextvars.copy_context().run, _unslotted, fn) for fn in fns[1:]]
    try:
        results = [fns[0]()]
        for future, fn in zip(futures, fns[1:]):
            if future.cancel():  # not started: run it here
                results.append(fn())
            elif future.done():
                results.append(future.result())
            else:
                with _waiting():
                    results.append(future.result())
        return results
    except BaseException:
        for future in futures:
            future.cancel()
        raise


class _Job:
    def __init__(self, level: int):
        self.level = level
        self.seq = float("inf")  # when it was first asked for without a claim
        # The requests waiting on it, each with the hook it gave its claim (Queue.run). The
        # hook holds the job and the claim, and the claim holds the hook: a cycle, which
        # keeps the job and its result until Python's cycle collector next runs, and it runs
        # seldom in a server that makes few objects and large arrays (one whose blocks are
        # 400 MB sat 60 GB above its cache, in results nothing could reach). So the hooks
        # are taken back from the claims when the job ends (Queue._settled).
        self.claims: dict[Claim, Callable[[], None]] = {}
        self.kept = False  # asked for without a claim: never dropped
        self.state = "new"  # new, waiting, running, done, dropped
        self.result: Any = None
        self.error: BaseException | None = None
        self.done = threading.Event()


def _arrival(job: _Job) -> float:
    """The earliest place in line among the requests still waiting on ``job`` (and work
    asked for with no request)."""
    return min([c.seq for c in job.claims] + [job.seq])


class Queue:
    """Jobs keyed by what they compute; see the module's description for the order."""

    def __init__(self, slots: int = 3):
        self.slots = slots
        self._cond = threading.Condition()
        self._jobs: dict[Any, _Job] = {}
        self._running = 0
        self.dropped = 0
        self.done_per_level: Counter[int] = Counter()
        self.seconds = 0.0

    def run(self, key: Any, level: int, compute: Callable[[], Any]) -> Any:
        """``compute()``'s result for ``key``, computed once however many ask at once."""
        claim = current_claim.get()
        if claim is not None and claim.cancelled:
            raise Cancelled  # its request was given up on: nothing more for it
        with self._cond:
            job = self._jobs.get(key)
            owner = job is None
            if owner:
                job = self._jobs[key] = _Job(level)
            if claim is None:
                job.kept = True
                job.seq = min(job.seq, next(_arrivals))
            elif claim not in job.claims:
                # Under the lock, so the job cannot end, and take its hooks back, before
                # the claim has this one. A claim cancelled already calls it here.
                hook = job.claims[claim] = lambda: self._release(key, job, claim)  # noqa: E731
                claim.on_cancel(hook)
        if not owner:
            if not job.done.is_set():
                with _waiting():
                    job.done.wait()
            if isinstance(job.error, Cancelled) and job.state != "dropped" and not (claim and claim.cancelled):
                # it gave up (``cancelled``) just as this request came to want it: run it anew
                return self.run(key, level, compute)
            if job.error is not None:
                raise job.error
            return job.result
        return self._own(key, job, compute, claim)

    def _own(self, key, job: _Job, compute, claim: Claim | None):
        with self._cond:
            if job.state == "new":
                job.state = "waiting"
            self._pump()
            waits = job.state == "waiting"
        if waits:  # not holding the lock while the slot is taken back
            with _waiting():
                with self._cond:
                    while job.state == "waiting":
                        self._cond.wait()
        with self._cond:
            if job.state == "dropped":
                raise Cancelled
        started = time.perf_counter()
        token = _current_job.set(job)
        try:
            job.result = compute()
            return job.result
        except BaseException as e:
            job.error = e
            raise
        finally:
            _current_job.reset(token)
            with self._cond:
                self._jobs.pop(key, None)
                self._running -= 1
                job.state = "done"
                if job.error is None:
                    self.done_per_level[job.level] += 1
                    self.seconds += time.perf_counter() - started
                self._pump()
            self._settled(job)

    def _settled(self, job: _Job) -> None:
        """``job`` has ended (done or dropped): take its hooks back from the claims of the
        requests that waited on it, so that nothing holds it or its result once they have
        theirs (see ``_Job.claims``), and wake them."""
        with self._cond:
            claims, job.claims = job.claims, {}
        for claim, hook in claims.items():
            claim.forget(hook)
        job.done.set()

    def _pump(self) -> None:  # holding the lock
        while self._running < self.slots:
            waiting = [j for j in self._jobs.values() if j.state == "waiting"]
            if not waiting:
                break
            best = min(waiting, key=lambda j: (j.level, _arrival(j)))  # finest, then first in line
            best.state = "running"
            self._running += 1
        self._cond.notify_all()

    def _release(self, key, job: _Job, claim: Claim) -> None:
        with self._cond:
            job.claims.pop(claim, None)
            if job.state not in ("new", "waiting") or job.claims or job.kept:
                return
            job.state = "dropped"
            self._jobs.pop(key, None)
            self.dropped += 1
            job.error = Cancelled()
            self._cond.notify_all()
        self._settled(job)

    def stats(self) -> dict:
        """Jobs running and waiting per level, dropped, done per level, and the time done took."""
        with self._cond:
            count = lambda state: dict(  # noqa: E731
                sorted(Counter(j.level for j in self._jobs.values() if j.state == state).items())
            )
            return {
                "running": count("running"),
                "waiting": count("waiting"),
                "dropped": self.dropped,
                "done": dict(sorted(self.done_per_level.items())),
                "seconds": round(self.seconds, 3),
            }


queues: dict[str, Queue] = {}  # the process's queues of expensive work, by name, for /api/queue
