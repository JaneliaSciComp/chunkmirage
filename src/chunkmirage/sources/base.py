from __future__ import annotations

import itertools
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from functools import partial

import numpy as np

from chunkmirage import demand
from chunkmirage.cache import LRUCache
from chunkmirage.core import KINDS, ArrayInfo, Box
from chunkmirage.fused import BLENDS, ramp, tent


class Source(ABC):
    """Read-only, random-access array. Everything upstream of an op is a ``Source``."""

    @property
    @abstractmethod
    def info(self) -> ArrayInfo: ...

    @abstractmethod
    def read(self, box: Box) -> np.ndarray:
        """Return data for ``box`` (must lie within ``info.shape``), shape == box.shape."""

    def read_into(self, box: Box, out: np.ndarray) -> np.ndarray:
        """``read(box)`` written into ``out``, any writable array of ``box``'s shape and the
        source's dtype (a view into a larger one, pinned memory for a copy to a GPU), and
        returned. Sources that assemble a read from parts override it to write each part
        in place; the default copies ``read``'s result."""
        out[...] = self.read(box)
        return out

    def read_padded(self, box: Box, fill=0, *, edge: bool = False, out: np.ndarray | None = None) -> np.ndarray:
        """Read ``box`` even if it pokes outside the array. Out-of-range voxels are ``fill``,
        or with ``edge`` the nearest voxel inside (so a filter sees no step at the border).
        Into ``out`` if given (as ``read_into``), else a new array, or the read itself when
        the box lies within the array."""
        clipped = box.clip(self.info.shape)
        if out is None:
            if clipped == box:
                return self.read(box)
            out = np.empty(box.shape, dtype=self.info.dtype)
        if clipped.empty:
            out[...] = fill
            return out
        inner = clipped.relative_to(box)
        self.read_into(clipped, out[inner.slices()])
        # what lies past the edge, an axis at a time: each band copies the voxels beside it,
        # already filled along the axes before it, so a corner gets its nearest voxel inside
        for axis, (a, b) in enumerate(zip(inner.start, inner.stop)):
            before = (slice(None),) * axis
            if a > 0:
                out[(*before, slice(0, a))] = out[(*before, slice(a, a + 1))] if edge else fill
            if b < box.shape[axis]:
                out[(*before, slice(b, None))] = out[(*before, slice(b - 1, b))] if edge else fill
        return out

    def cache_key(self) -> str:
        """Stable identity used to build cache keys for downstream stages."""
        return f"{type(self).__name__}:{id(self)}"


class KindSource(Source):
    """``inner`` with its values said to be ``kind`` (``ArrayInfo.kind``), whatever it
    guessed: a uint32 image, or labels stored as uint16."""

    def __init__(self, inner: Source, kind: str | None):
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")
        self.inner = inner
        self._info = inner.info.with_(kind=kind)
        self._key = f"kind={kind}:{inner.cache_key()}"  # resampled and downsampled differently

    @property
    def info(self) -> ArrayInfo:
        return self._info

    def cache_key(self) -> str:
        return self._key

    def read(self, box: Box) -> np.ndarray:
        return self.inner.read(box)

    def read_into(self, box: Box, out: np.ndarray) -> np.ndarray:
        return self.inner.read_into(box, out)


class ChunkedSource(Source):
    """A source materialized chunk-by-chunk via ``compute_chunk`` and memoized in an LRU.

    ``read(box)`` gathers the covering chunks (from cache or freshly computed) and slices.
    This is the single mechanism behind *both* raw-source caching and per-stage caching:
    every pipeline stage is exposed to the next one as a ``ChunkedSource``.
    """

    def __init__(
        self,
        info: ArrayInfo,
        compute_chunk: Callable[[tuple[int, ...]], np.ndarray],
        cache: LRUCache | None,
        key: str,
        keep: bool = False,
    ):
        self._info = info
        self._compute = compute_chunk
        self._cache = cache
        self._key = key
        #: kept in the cache's folder too, if it has one (``LRUCache.disk``): a stage slow
        #: enough to be worth it, whose key means the same in every process
        self.keep = keep
        #: the overlapping blocks this stage is blended from, if any (an op with ``overlap``)
        self.blocks: BlockSource | None = None
        #: what computing a chunk reads, if said: the source and the box of it for a chunk's
        #: index (``Pipeline.plan`` follows it)
        self.reads: tuple[Source, Callable[[tuple[int, ...]], Box]] | None = None
        # In-flight computations keyed by chunk index: concurrent requests for the same chunk
        # (a viewer retrying, or two clients) wait for one computation instead of duplicating it.
        self._inflight: dict[tuple[int, ...], threading.Event] = {}
        self._inflight_lock = threading.Lock()
        # chunks being computed now: when each began and by how many callers (an uncached
        # stage may compute one chunk for two at once), for ``computing``
        self._busy: dict[tuple[int, ...], list] = {}

    @property
    def info(self) -> ArrayInfo:
        return self._info

    def computing(self) -> list[tuple[tuple[int, ...], float]]:
        """The chunks being computed now, each with the seconds since it began: where the
        work is, for a viewer to show. A chunk waited for in another process sharing the
        cache's folder counts too."""
        now = time.monotonic()
        with self._inflight_lock:
            return [(index, now - began) for index, (began, _) in self._busy.items()]

    @contextmanager
    def _working(self, index: tuple[int, ...]) -> Iterator[None]:
        with self._inflight_lock:
            entry = self._busy.setdefault(index, [time.monotonic(), 0])
            entry[1] += 1
        try:
            yield
        finally:
            with self._inflight_lock:
                entry[1] -= 1
                if entry[1] == 0 and self._busy.get(index) is entry:
                    del self._busy[index]

    def cache_key(self) -> str:
        return self._key

    @property
    def cached(self) -> bool:
        """Whether this stage memoizes its chunks."""
        return self._cache is not None

    def in_cache(self, index: Sequence[int]) -> bool:
        """Whether chunk ``index`` is held in the cache now (computed, and not evicted)."""
        return self._cache is not None and (self._key, tuple(int(i) for i in index)) in self._cache

    def elsewhere(self, index: Sequence[int]) -> bool:
        """Whether chunk ``index`` is in the cache's folder, or being computed for it by some
        process (a kept stage of a cache with a folder; else ``False``)."""
        disk = self._cache.disk if self._cache is not None and self.keep else None
        return disk is not None and disk.has_or_claimed((self._key, tuple(int(i) for i in index)))

    def chunk_box(self, index: Sequence[int]) -> Box:
        """What chunk ``index`` covers: ``compute_chunk`` returns an array of its shape."""
        return self._info.chunk_box(index)

    def covering(self, box: Box) -> list[tuple[int, ...]]:
        """The chunks a read of ``box`` (within the array) takes data from."""
        return list(self._info.chunks_covering(box))

    def chunk(self, index: Sequence[int]) -> np.ndarray:
        """Chunk ``index`` as an array of shape ``chunk_box(index).shape`` (edge-clipped)."""
        index = tuple(int(i) for i in index)
        if self._cache is None:
            with self._working(index):
                return self._compute_checked(index)
        while True:
            hit = self._cache.get((self._key, index))
            if hit is not None:
                return hit
            with self._inflight_lock:
                event = self._inflight.get(index)
                if event is None:
                    event = self._inflight[index] = threading.Event()
                    owner = True
                else:
                    owner = False
            if not owner:
                # Its slot is free meanwhile (demand.Slots): the owner may have given its own
                # up to wait on queued work, and takes one back to finish. Held here, by as
                # many requests for the chunk as there are slots, it never could.
                with demand._waiting():
                    event.wait()
                continue  # the owner has cached it (or failed); re-check the cache
            try:
                disk = self._cache.disk if self.keep else None
                with self._working(index):
                    if disk is None:
                        data = self._compute_checked(index)
                    else:  # made once among the processes sharing the folder
                        data = disk.compute((self._key, index), partial(self._compute_checked, index))
                self._cache.put((self._key, index), data)
                return data
            finally:
                with self._inflight_lock:
                    self._inflight.pop(index, None)
                event.set()

    def _compute_checked(self, index: tuple[int, ...]) -> np.ndarray:
        data = np.ascontiguousarray(self._compute(index))
        expected = self.chunk_box(index).shape
        if data.shape != expected:
            raise ValueError(
                f"{self._key}: compute_chunk{index} returned shape {data.shape}, expected {expected}"
            )
        return data

    def read(self, box: Box) -> np.ndarray:
        info = self._info
        # Fast path: the box is exactly one chunk.
        idx = tuple(a // c for a, c in zip(box.start, info.chunk_shape))
        if info.chunk_box(idx) == box:
            return self.chunk(idx)
        return self.read_into(box, np.empty(box.shape, dtype=info.dtype))

    def read_into(self, box: Box, out: np.ndarray) -> np.ndarray:
        def put(data, into, of):  # chunks are disjoint: they may be put at once
            out[into] = data[of]

        self._each(self._pieces(box), put)
        return out

    def _pieces(self, box: Box) -> list[tuple]:
        """``(index, where in box, where in the chunk)`` for each chunk ``box`` reaches, as
        slices worked out an axis at a time: a read of hundreds of chunks spends its time
        copying them, not in arithmetic per chunk."""
        axes = []
        for a, b, c in zip(box.start, box.stop, self._info.chunk_shape):
            axis = []
            for i in range(a // c, (b - 1) // c + 1):
                lo, hi = max(a, i * c), min(b, i * c + c)
                axis.append((i, slice(lo - a, hi - a), slice(lo - i * c, hi - i * c)))
            axes.append(axis)
        return [
            (tuple(p[0] for p in piece), tuple(p[1] for p in piece), tuple(p[2] for p in piece))
            for piece in itertools.product(*axes)
        ]

    def _each(self, parts: list[tuple], fn: Callable) -> list:
        """``fn(chunk, *rest)`` for each part ``(index, *rest)``: those whose chunk is cached
        here, the rest computed at once (``demand.gather``)."""
        out: list = [None] * len(parts)
        todo = []
        cache = self._cache
        for i, (index, *rest) in enumerate(parts):
            key = (self._key, index)
            data = cache.get(key) if cache is not None and key in cache else None
            if data is not None:
                out[i] = fn(data, *rest)
            else:
                todo.append(i)

        def computed(index, *rest):
            return fn(self.chunk(index), *rest)

        for i, result in zip(todo, demand.gather([partial(computed, *parts[i]) for i in todo])):
            out[i] = result
        return out


class BlockSource(ChunkedSource):
    """Chunks that overlap: block ``index`` is chunk ``index`` of ``info`` and ``overlap``
    voxels around it along the last axes (past the array's edge too, so every block has the
    one shape), each computed from its inputs alone and memoized as a chunk is. ``offset``
    moves the blocks that many voxels back along those axes (half a chunk: a block on each
    corner where chunks meet, an op's ``block_phase="corner"``), with one more block along
    each axis moved. ``read`` blends them: a voxel is the mean of every block reaching it,
    each weighted by ``blend``: ``"tent"``, 1 over its own region (its chunk, moved by the
    offset) and less the further into its overlap (``fused.tent``), or ``"ramp"``, most at
    its centre and least at its faces (``fused.ramp``). So the result turns smoothly from one
    block's values to the next's instead of stepping where they meet, and is the same
    whatever order the blocks are computed in. An integer output is rounded after the
    mean. The blocks of an op with ``overlap``; the leading axes (before the last
    ``len(overlap)``) are read whole."""

    def __init__(
        self,
        info: ArrayInfo,
        overlap: Sequence[int],
        compute_block: Callable[[tuple[int, ...]], np.ndarray],
        cache: LRUCache | None,
        key: str,
        offset: Sequence[int] | None = None,
        blend: str = "tent",
        keep: bool = False,
    ):
        super().__init__(info, compute_block, cache, key, keep)
        self.overlap = tuple(int(o) for o in overlap)
        self.offset = tuple(int(o) for o in offset) if offset is not None else (0,) * len(self.overlap)
        if len(self.offset) != len(self.overlap):
            raise ValueError(f"{key}: offset {self.offset} is not one per axis of overlap {self.overlap}")
        if blend not in BLENDS:
            raise ValueError(f"{key}: blend {blend!r} is not one of {', '.join(BLENDS)}")
        self.blend = blend

    @property
    def grid(self) -> tuple[int, ...]:
        """How many blocks there are along each axis: as many as chunks, one more along an
        axis whose blocks are moved."""
        info, k = self._info, len(self.overlap)
        lead = info.ndim - k
        spatial = zip(info.shape[lead:], info.chunk_shape[lead:], self.offset)
        return info.chunk_grid[:lead] + tuple(-(-(n + f) // c) for n, c, f in spatial)

    def core(self, index: Sequence[int]) -> Box:
        """Block ``index``'s own region along the last axes: its chunk, moved by the offset."""
        k = len(self.overlap)
        chunk = Box.from_chunk(index[len(index) - k :], self._info.chunk_shape[self._info.ndim - k :])
        return Box(
            tuple(a - f for a, f in zip(chunk.start, self.offset)),
            tuple(b - f for b, f in zip(chunk.stop, self.offset)),
        )

    def chunk_box(self, index: Sequence[int]) -> Box:
        """Block ``index``'s extent: its own region, not clipped to the array along the last
        axes, padded by the overlap."""
        info, k = self._info, len(self.overlap)
        lead = info.ndim - k
        whole = Box.from_chunk(index[:lead], info.chunk_shape[:lead]).clip(info.shape[:lead])
        core = self.core(index)
        return Box(
            whole.start + tuple(a - o for a, o in zip(core.start, self.overlap)),
            whole.stop + tuple(b + o for b, o in zip(core.stop, self.overlap)),
        )

    def covering(self, box: Box) -> list[tuple[int, ...]]:
        """The blocks whose extent reaches ``box``."""
        info, k = self._info, len(self.overlap)
        lead = info.ndim - k
        chunks, grid = info.chunk_shape[lead:], self.grid[lead:]
        spatial = list(zip(box.start[lead:], box.stop[lead:], self.overlap, self.offset, chunks, grid))
        first = [max((a + f - o) // c, 0) for a, _, o, f, c, _ in spatial]
        last = [min((b - 1 + f + o) // c, g - 1) for _, b, o, f, c, g in spatial]
        ahead = tuple(a // c for a, c in zip(box.start[:lead], info.chunk_shape[:lead]))
        return [ahead + tuple(int(lo + r) for lo, r in zip(first, rel))
                for rel in np.ndindex(*[hi - lo + 1 for lo, hi in zip(first, last)])]

    def read(self, box: Box) -> np.ndarray:
        info, k = self._info, len(self.overlap)
        lead = info.ndim - k
        acc = np.zeros(box.shape, np.float64)
        total = np.zeros(box.shape[lead:], np.float64)
        parts = []
        for index in self.covering(box):
            extent = self.chunk_box(index)
            inter = Box(
                tuple(max(a, b) for a, b in zip(box.start, extent.start)),
                tuple(min(a, b) for a, b in zip(box.stop, extent.stop)),
            )
            if not inter.empty:
                parts.append((index, extent, inter))
        # the blocks computed at once, then summed here (they overlap)
        pieces = self._each(parts, lambda data, extent, inter: data[inter.relative_to(extent).slices()])
        for (index, extent, inter), data in zip(parts, pieces):
            if self.blend == "ramp":
                weight = ramp(inter.start[lead:], inter.stop[lead:], extent.start[lead:], extent.stop[lead:])
            else:
                core = self.core(index)
                weight = tent(inter.start[lead:], inter.stop[lead:], core.start, core.stop, self.overlap)
            dst = inter.relative_to(box).slices()
            acc[dst] += weight * data
            total[dst[lead:]] += weight
        out = acc / total
        if info.dtype.kind in "iub":
            out = np.rint(out)
        return out.astype(info.dtype)


class MultiscaleSource:
    """An ordered list of ``Source`` levels, s0 = full resolution. ``shader`` is a
    Neuroglancer shader the viewer should show the data with (its channel axis then being
    a shader channel), for sources whose channels mean something particular. ``cached``
    says a pipeline should keep no copy of the levels' chunks in a stage of its own: they
    are cached stages already (another dataset's, ``dataset://``), or must be read afresh
    each time (``coverage://``). ``prepare``, if given, is called for the work that makes
    the levels' chunks cheaper and can be done before any is asked for (fits they
    all draw on, say): it returns ``(key, make)`` pairs, ``key`` the one ``make()`` keeps its result
    under in the cache's folder. A worker with nothing asked of it does them
    (``chunkmirage.workers``)."""

    def __init__(
        self,
        levels: Sequence[Source],
        name: str = "",
        shader: str | None = None,
        cached: bool = False,
        prepare=None,
    ):
        if not levels:
            raise ValueError("need at least one level")
        self.levels = list(levels)
        self.name = name
        self.shader = shader
        self.cached = cached
        self.prepare = prepare

    def __len__(self) -> int:
        return len(self.levels)

    def __getitem__(self, i: int) -> Source:
        return self.levels[i]

    def __iter__(self):
        return iter(self.levels)

    def cache_key(self) -> str:
        return "|".join(lvl.cache_key() for lvl in self.levels)

    def level_for(self, voxel_size: Sequence[float], rtol: float = 0.01) -> tuple[int, bool]:
        """The level to read data at ``voxel_size`` from (its last axes, in the source's
        units), and whether it is at that size: one that is (within ``rtol``), else the
        coarsest finer on every axis (resampled down, never up), else level 0."""
        want = np.asarray(voxel_size, dtype=float)
        best = 0
        for i, lvl in enumerate(self.levels):
            v = np.asarray(lvl.info.voxel_size[-len(want) :], dtype=float)
            if np.allclose(v, want, rtol=rtol, atol=0):
                return i, True
            if np.all(v <= want * (1 + rtol)):
                best = i
        return best, False

    def nearest_level(
        self, voxel_size: Sequence[float], *, fitted: bool = False, axes: Sequence[int] | None = None
    ) -> int:
        """The level whose voxel size (its last axes, or ``axes``) is nearest ``voxel_size``,
        by ratio (the sum over axes of the size's log ratio); the finer of two as near.
        ``fitted``: a level computed on finer voxels than its own is matched by those
        (``ArrayInfo.computed_from``), as a lattice's by the image level it was fitted on:
        that input's last axes, whatever ``axes`` says of the level's own."""
        want = np.log(np.asarray(voxel_size, dtype=float))

        def vox(info: ArrayInfo) -> np.ndarray:
            if fitted and info.computed_from is not None:  # its own rank and axes
                return np.asarray(info.computed_from.voxel_size, dtype=float)[-len(want) :]
            sizes = np.asarray(info.voxel_size, dtype=float)
            return sizes[list(axes)] if axes is not None else sizes[-len(want) :]

        dist = [float(np.abs(np.log(vox(lvl.info)) - want).sum()) for lvl in self.levels]
        return min(range(len(dist)), key=lambda i: (round(dist[i], 9), i))
