"""Pipeline: a multiscale source followed by ops, exposed level-by-level as ChunkedSources.

Ops are grouped into segments ending at each ``cache=True`` op. A segment is one
``ChunkedSource`` stage whose ``compute_chunk(idx)`` reads the box padded by the segment's
total halo from the previous stage, runs its ops back to back, and crops. Cache keys are
``(stage_hash, chunk_index)`` where ``stage_hash`` covers the source identity and every op
up to and including *k*, so editing op *k* invalidates exactly stages *k..n*.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field

from chunkmirage import demand, fused
from chunkmirage.cache import LRUCache
from chunkmirage.core import ArrayInfo, Box
from chunkmirage.meshes import MeshSpec
from chunkmirage.ops.base import Op, ops_from_specs
from chunkmirage.ops.downsample import Downsample
from chunkmirage.sources.base import BlockSource, ChunkedSource, MultiscaleSource, Source


class PipelineSpec(BaseModel):
    """JSON-serializable description of a pipeline (what the REST API and CLI exchange)."""

    source: str
    ops: list[dict[str, Any]] = Field(default_factory=list)
    chunk_shape: list[int] | None = None
    cache_source: bool = True
    keep_source: bool = Field(
        False,
        description="Keep the source's chunks (stage 0) in the cache's folder too, if it has one, "
        "as the output of cached ops is: for a source that computes (warp://, stitch://), "
        "whose chunks are then made by one of the processes sharing the folder and "
        "read by the rest. Not for a stored source: its chunks are on disk already.",
    )
    voxel_size: list[float] | None = None
    units: list[str] | None = None
    axes: list[str] | None = None
    translation: list[float] | None = None
    axes_order: Literal["stored", "zyx"] | list[str] = Field(
        "stored",
        description="The order a stored array's axes come in: 'stored' as the store has "
        "them; 'zyx' the axes named z, y and x last, in that order, the others first (for "
        "data stored x, y, z, as ops and models indexing by position expect); or every "
        "axis name in order. Names, voxel size and placement move with the data, and the "
        "overrides above are in this order",
    )
    select: dict[str, int] | None = Field(
        None,
        description='Pin non-spatial axes to one index each, e.g. {"c": 1, "t": 0}: the '
        "pipeline sees that channel of that time point, without those axes",
    )
    levels: list[int] | None = Field(
        None,
        description="Keep only these levels of the source, finest first, e.g. [0] for its "
        "full resolution alone (a viewer zoomed out then reads that level, as it would a "
        "volume stored without a pyramid)",
    )
    mesh: MeshSpec | None = Field(
        None, description="What the dataset's mesh frontend meshes (default: a surface at 128)"
    )
    kind: Literal["image", "label", "mask"] | None = Field(
        None,
        description="What the source's values are, over what it guesses: stored arrays take "
        "integers of 32 bits or more for labels (resampled by nearest voxel, downsampled by "
        "their most common value) and booleans for masks; 'image' for a uint32 image",
    )
    input_level: Literal["resample", "nearest"] = Field(
        "resample",
        description="For an op that reads one voxel size (a model trained at one "
        "resolution) when no level has it: 'resample' reads a finer level resampled to "
        "it; 'nearest' reads the nearest level as it is, cheaper, the output then on that "
        "level's voxels (the API reports what was read)",
    )
    level_rtol: float = Field(
        0.01,
        gt=0,
        lt=1,
        description="How far, relatively, a level's voxel size may be from the one an op "
        "asks for and still be read as it is",
    )
    coarse: Literal["none", "compute"] = Field(
        "none",
        description="For an op that reads one voxel size: 'none' serves the level it runs "
        "on alone, so every chunk asked for is one of its own (a viewer zoomed out reads "
        "that level, as it would a volume stored without a pyramid); 'compute' adds the "
        "source's coarser levels, each downsampled from its output, so a coarse chunk "
        "runs the op on all of that level under it",
    )
    padding: Literal["edge", "zero"] = Field(
        "edge",
        description="What ops with a halo see past the volume's edge: 'edge' repeats the "
        "outermost voxels (no step at the border), 'zero' pads with zeros (as a model "
        "trained on zero-padded blocks expects)",
    )


class SelectSource(Source):
    """``inner`` with some axes pinned to one index each and dropped: one channel of a
    multichannel image, one time point of a series. Reads only that index."""

    def __init__(self, inner: Source, pinned: dict[int, int]):
        self.inner = inner
        self.pinned = pinned  # axis -> index
        i = inner.info
        keep = [a for a in range(i.ndim) if a not in pinned]
        self._keep = keep
        self._info = ArrayInfo(
            shape=tuple(i.shape[a] for a in keep),
            dtype=i.dtype,
            chunk_shape=tuple(i.chunk_shape[a] for a in keep),
            voxel_size=tuple(i.voxel_size[a] for a in keep),
            units=tuple(i.units[a] for a in keep),
            axes=tuple(i.axes[a] for a in keep),
            translation=tuple(i.translation[a] for a in keep),
            kind=i.kind,
        )
        tag = ",".join(f"{i.axes[a]}={v}" for a, v in sorted(pinned.items()))
        self._key = f"select:{tag}:{inner.cache_key()}"

    @property
    def info(self) -> ArrayInfo:
        return self._info

    def cache_key(self) -> str:
        return self._key

    def _inner_box(self, box: Box) -> Box:
        start, stop, k = [], [], 0
        for a in range(self.inner.info.ndim):
            if a in self.pinned:
                start.append(self.pinned[a])
                stop.append(self.pinned[a] + 1)
            else:
                start.append(box.start[k])
                stop.append(box.stop[k])
                k += 1
        return Box(tuple(start), tuple(stop))

    def read(self, box: Box) -> np.ndarray:
        return self.inner.read(self._inner_box(box)).reshape(box.shape)

    def read_into(self, box: Box, out: np.ndarray) -> np.ndarray:
        self.inner.read_into(self._inner_box(box), np.expand_dims(out, tuple(sorted(self.pinned))))
        return out


def keep_levels(source: MultiscaleSource, levels: list[int]) -> MultiscaleSource:
    """``source`` with only ``levels``, which must be its own, finest first."""
    if not levels or levels != sorted(set(levels)) or not 0 <= levels[0] <= levels[-1] < len(source):
        raise ValueError(f"levels {levels}: distinct levels of the source's {len(source)}, finest first")
    return MultiscaleSource(
        [source.levels[i] for i in levels],
        name=source.name,
        shader=source.shader,
        cached=source.cached,
        prepare=source.prepare,
    )


def select_axes(source: MultiscaleSource, select: dict[str, int]) -> MultiscaleSource:
    """``source`` with the axes named in ``select`` pinned to those indices, every level."""
    info = source.levels[0].info
    pinned = {}
    for name, index in select.items():
        if name not in info.axes:
            raise ValueError(f"select {name}={index}: the source has axes {info.axes}")
        a = info.axes.index(name)
        if name in ("z", "y", "x"):
            raise ValueError(f"select {name}={index}: only non-spatial axes can be pinned")
        if not 0 <= index < info.shape[a]:
            raise ValueError(f"select {name}={index}: the {name} axis has {info.shape[a]} entries")
        pinned[a] = int(index)
    levels = [SelectSource(lvl, pinned) for lvl in source.levels]
    return MultiscaleSource(levels, name=source.name, cached=source.cached, prepare=source.prepare)


def _queue_for(ops: Sequence[Op]) -> demand.Queue | None:
    """The queue an op with ``slots`` runs through (one per op name, process-wide, so every
    pipeline using it shares its slots), or None."""
    op = next((op for op in ops if op.slots), None)
    if op is None:
        return None
    queue = demand.queues.setdefault(f"op {op.name}", demand.Queue(slots=int(op.slots)))
    queue.slots = int(op.slots)
    return queue


def _output_chunks(prev: ArrayInfo, out: ArrayInfo, scale: Sequence[float], keep: bool) -> tuple[int, ...]:
    """The chunk shape of a stage's output along the axes its ops keep (the last
    ``len(scale)``). ``keep``: the input's, as a stored pyramid level keeps its chunks
    (the levels made by ``downsample`` from an op at one resolution). Else what the ops'
    ``output_info`` set, if they changed it; else, on a coarser grid, the input's chunk
    divided by the factor where that is whole (one vector per 24 voxels in chunks of 96:
    4 a chunk, each reading one input chunk), the input's as it is otherwise."""
    k = len(scale)
    prev_c, out_c = prev.chunk_shape[-k:], out.chunk_shape[-k:]
    if keep:
        return prev_c
    if out_c != prev_c:
        return out_c
    chunks = []
    for c, f in zip(prev_c, scale):
        d = c / f
        chunks.append(int(round(d)) if f > 1 + 1e-9 and abs(d - round(d)) < 1e-9 and d >= 1 else c)
    return tuple(chunks)


#: where an op's overlapping blocks sit (``Op.block_phase``)
BLOCK_PHASES = ("centred", "corner")


def _has_overlap(op: Op) -> bool:
    o = op.overlap
    return any(o) if isinstance(o, (tuple, list)) else bool(o)


def _fused_stage(
    prev: Source,
    ops: Sequence[Op],
    cache: LRUCache | None,
    key: str,
    level: int = 0,
    padding: str = "edge",
    keep_chunks: bool = False,
    blocks_cache: LRUCache | None = None,
) -> ChunkedSource:
    """One pipeline stage running ``ops`` back to back on a block padded by their total halo.

    Fusing consecutive uncached ops keeps the read footprint small: one output chunk reads
    the upstream box once, padded by the *sum* of the halos, instead of pulling overlapping
    chunks through a separate grid per op (which compounds to hundreds of upstream chunks).
    Values near the padded border are wrong after each op, but the padding is exactly the
    sum of halos so the cropped centre is correct.

    An op with ``overlap`` (a stage of its own, ``_chain``) computes blocks of its chunk plus
    the overlap, cached in ``blocks_cache`` (``cache`` if none is given) as a stage of their
    own, and its chunks are their blend (``BlockSource``); the stage returned has them as
    ``blocks``.
    """
    prev_info = prev.info
    # An op may consume leading axes (the channels of a stack:// source, for `contacts`), or
    # add some (a model's channels): those are read, and chunked, whole; the halo pads the
    # axes the ops keep. The first op may change the grid (`downsample`, a model writing
    # coarser voxels than it reads, a block matcher writing one vector per lattice node):
    # its input is then read on the input's grid (chunkmirage.fused, which the browser
    # engine runs too), and the output's chunks follow the grid (`_output_chunks`).
    info, lead, total_halo = fused.plan(prev_info, ops)
    scale = fused.scale(prev_info, ops)
    kept = len(total_halo)
    info = info.with_(chunk_shape=info.shape[: info.ndim - kept] + _output_chunks(prev_info, info, scale, keep_chunks))
    fused.input_box(prev_info, info.chunk_box((0,) * info.ndim), lead, total_halo, scale)  # whole voxels, or why not
    first = ops[0].for_level(info) if ops else None
    # an op whose output is cached is slow enough to keep in the cache's folder too, if it has one
    keep = bool(ops) and ops[-1].cached
    overlap = first.overlap_for(kept) if first is not None else (0,) * kept
    if any(overlap) and len(ops) > 1:
        raise ValueError(f"op {ops[0].name!r} has an overlap: it must be a stage of its own")

    # An op with slots runs through its queue: read first, so a slot is only held computing,
    # and in the order the queue keeps (finest level first; dropped if no request waits)
    queue = _queue_for(ops)

    def compute(out_box: Box, idx: tuple[int, ...], stage_key: str) -> np.ndarray:
        in_box = fused.input_box(prev_info, out_box, lead, total_halo, scale)
        buf = first.input_buffer(in_box.shape, prev_info.dtype) if first is not None else None
        if buf is not None and (buf.shape != in_box.shape or buf.dtype != prev_info.dtype):
            raise ValueError(
                f"op {first.name!r}: input_buffer gave {buf.shape} {buf.dtype}, "
                f"not {in_box.shape} {prev_info.dtype}"
            )
        # past the volume's edge: its outermost voxels repeated (no step there), or zeros
        block = prev.read_padded(in_box, edge=padding == "edge", out=buf)

        def run():
            out = fused.run(ops, block, in_box, out_box, info, total_halo, scale)
            # the op may reuse its buffer: what is cached must not be a view of it
            return out.copy() if buf is not None and np.may_share_memory(out, buf) else out

        return run() if queue is None else queue.run((stage_key, idx), level, run)

    def reads(box_of):  # what a chunk's computation reads, for Pipeline.plan
        return prev, lambda idx: fused.input_box(prev_info, box_of(idx), lead, total_halo, scale)

    if not any(overlap):
        stage = ChunkedSource(info, lambda idx: compute(info.chunk_box(idx), idx, key), cache, key, keep)
        stage.reads = reads(info.chunk_box)
        return stage
    # the blocks, chunk plus overlap, each from its inputs alone; the chunk is their blend.
    # On corners, the blocks sit half a chunk back (the op's digest, so the key, says so).
    phase, blend = first.block_phase, first.blend
    if phase not in BLOCK_PHASES:
        raise ValueError(f"op {first.name!r}: block_phase {phase!r} is not one of {', '.join(BLOCK_PHASES)}")
    if blend not in fused.BLENDS:
        raise ValueError(f"op {first.name!r}: blend {blend!r} is not one of {', '.join(fused.BLENDS)}")
    chunks = info.chunk_shape[info.ndim - kept :]
    offset = tuple(c // 2 for c in chunks) if phase == "corner" else (0,) * kept
    bkey = f"blocks:{key}"
    blocks = BlockSource(
        info,
        overlap,
        lambda idx: compute(blocks.chunk_box(idx), idx, bkey),
        cache if blocks_cache is None else blocks_cache,
        bkey,
        offset=offset,
        blend=blend,
        keep=keep,
    )
    blocks.reads = reads(blocks.chunk_box)
    stage = ChunkedSource(info, lambda idx: blocks.read(info.chunk_box(idx)), cache, key, keep)
    stage.blocks = blocks
    stage.reads = blocks, info.chunk_box
    return stage


def _digest(*parts) -> str:
    return hashlib.sha1("|".join(map(str, parts)).encode()).hexdigest()[:12]


def _changes_grid(a: ArrayInfo, b: ArrayInfo) -> bool:
    k = min(a.ndim, b.ndim)
    return any(abs(float(w) - float(v)) > 1e-9 * max(abs(float(v)), 1.0)
               for v, w in zip(a.voxel_size[-k:], b.voxel_size[-k:]))


class BlockMeanSource(Source):
    """``inner`` on voxels ``factor`` times bigger along its last axes, each the mean of the
    block it covers (rounded back to an integer dtype), as a stored pyramid level is made.
    The array's last block along an axis repeats its edge (``downsample``)."""

    def __init__(self, inner: Source, factor: Sequence[int]):
        self.inner, self.factor = inner, [int(f) for f in factor]
        k = len(self.factor)
        info = inner.info
        self._info = info.rescaled([v * f for v, f in zip(info.voxel_size[-k:], self.factor)])
        self._down = Downsample(factor=self.factor)  # its mode is the mean
        self._key = f"blockmean:{tuple(self.factor)}:{inner.cache_key()}"

    @property
    def info(self) -> ArrayInfo:
        return self._info

    def cache_key(self) -> str:
        return self._key

    def read(self, box: Box) -> np.ndarray:
        k, lead = len(self.factor), box.ndim - len(self.factor)
        stop = self.inner.info.shape[-k:]
        start = box.start[:lead] + tuple(a * f for a, f in zip(box.start[lead:], self.factor))
        end = box.stop[:lead] + tuple(min(b * f, n) for b, f, n in zip(box.stop[lead:], self.factor, stop))
        return self._down.apply(self.inner.read(Box(start, end)))


def _resampled(src: Source, voxel_size: Sequence[float]) -> Source:
    """``src`` on voxels of ``voxel_size`` along its last axes, over the same extent (voxel
    centres as ``ArrayInfo.rescaled`` puts them). Along axes it shrinks by a whole factor of
    2 or more, each voxel is the mean of the block it covers (sampling only the middle of a
    block of 3 or 4 aliases); the rest linearly; labels and masks by nearest voxel."""
    from chunkmirage.sources.scene import SceneLevelSource
    from chunkmirage.transforms import Affine

    info, m = src.info, len(voxel_size)
    labels = info.kind in ("label", "mask")
    ratio = [float(w) / float(v) for v, w in zip(info.voxel_size[-m:], voxel_size)]
    whole = [round(r) if r >= 2 - 1e-6 and abs(r - round(r)) < 1e-6 else 1 for r in ratio]
    if not labels and any(f > 1 for f in whole):
        src = BlockMeanSource(src, whole)
        if all(f > 1 or abs(r - 1) < 1e-9 for f, r in zip(whole, ratio)):
            return src
        info = src.info
    out = info.rescaled(voxel_size)
    step = [w / v for v, w in zip(info.voxel_size[-m:], out.voxel_size[-m:])]
    shift = [(t_out - t) / v for t, t_out, v in zip(info.translation[-m:], out.translation[-m:], info.voxel_size[-m:])]
    order = 0 if info.kind in ("label", "mask") else 1
    key = f"resampled:{tuple(voxel_size)}:{src.cache_key()}"
    return SceneLevelSource(src, Affine.scale_translation(step, shift), out, info.ndim - m, order, key)


class Pipeline:
    """A source's levels through ``ops``. Ops run on every level, except from the first op
    with an input voxel size (``Op.input_voxel_size``, a model trained at one resolution):
    that one runs on one level (the source's at that size, else one resampled to it), its
    output is cached, and that level is the output's only one; with ``coarse="compute"``
    the coarser levels are made from it by ``downsample``, by the source pyramid's own
    factors, and the ops after it run on every level."""

    def __init__(
        self,
        source: MultiscaleSource,
        ops: Sequence[Op | dict] = (),
        *,
        cache: LRUCache | None = None,
        chunk_shape: Sequence[int] | None = None,
        cache_source: bool = True,
        keep_source: bool = False,
        spec: PipelineSpec | None = None,
        padding: str = "edge",
        input_level: str = "resample",
        level_rtol: float = 0.01,
        coarse: str = "none",
    ):
        if padding not in ("edge", "zero"):
            raise ValueError(f"padding must be 'edge' or 'zero', got {padding!r}")
        if input_level not in ("resample", "nearest"):
            raise ValueError(f"input_level must be 'resample' or 'nearest', got {input_level!r}")
        if coarse not in ("none", "compute"):
            raise ValueError(f"coarse must be 'none' or 'compute', got {coarse!r}")
        self.source = source
        self.ops: list[Op] = ops_from_specs(ops)
        self.cache = cache if cache is not None else LRUCache()
        if source.cached:  # another dataset's stages: cached there already (dataset://)
            cache_source = False
        self.spec = spec
        self.padding = padding
        self.keep_source = bool(keep_source and cache_source)
        self._options = {
            "chunk_shape": chunk_shape,
            "cache_source": cache_source,
            "keep_source": keep_source,
            "padding": padding,
            "input_level": input_level,
            "level_rtol": level_rtol,
            "coarse": coarse,
        }
        self.levels: list[ChunkedSource] = []
        #: per level, its stages in order on that level's grid: the raw stage (or the
        #: ``downsample`` level made from an op at one resolution), then one per segment of
        #: ops, the last being the level itself (``coverage://`` reads what the cache holds
        #: of the last cached one)
        self.stages: list[list[ChunkedSource]] = []
        #: what the op with an input voxel size reads: {op, index, wanted, level, voxel_size,
        #: resampled}; None if no op has one
        self.input_read: dict | None = None
        pinned = next((i for i, op in enumerate(self.ops) if op.input_voxel_size() is not None), None)
        if pinned is None:
            for lvl_i, raw in enumerate(source.levels):
                stage, h = self._raw(raw, lvl_i, chunk_shape, cache_source)
                stages = [stage]
                self.levels.append(self._chain(stage, self.ops, self._padded(h), lvl_i, stages)[0])
                self.stages.append(stages)
            return
        pre, op, post = self.ops[:pinned], self.ops[pinned], self.ops[pinned + 1 :]
        want = tuple(float(v) for v in op.input_voxel_size())
        at, exact = source.level_for(want, rtol=level_rtol)
        if not exact and input_level == "nearest":
            at, exact = source.nearest_level(want), True
        raw = source.levels[at] if exact else _resampled(source.levels[at], want)
        self.input_read = {
            "op": op.name,
            "index": pinned,
            "wanted": list(want),
            "level": at,
            "voxel_size": [float(v) for v in raw.info.voxel_size[-len(want) :]],
            "resampled": not exact,
        }
        stage, h = self._raw(raw, at, chunk_shape, cache_source)
        stages = [stage]
        stage, h = self._chain(stage, pre, self._padded(h), 0, stages)
        h = _digest(h, op.digest())
        # cached whatever the op says: every coarser level is made from it, and its chunks
        # (the pipeline's, in its own voxels) are the pyramid's, as a stored one's are
        finer: ChunkedSource = _fused_stage(stage, [op], self.cache, f"{op.name}:{h}", 0, self.padding, keep_chunks=True)
        stages.append(finer)
        self.levels.append(self._chain(finer, post, h, 0, stages)[0])
        self.stages.append(stages)
        # coarse="none": that level alone, so nothing asked for runs the op on more than itself
        for k in range(at + 1, len(source.levels) if coarse == "compute" else 0):
            a, b = (source.levels[i].info.voxel_size[-len(want) :] for i in (k - 1, k))
            factor = [max(1, round(float(y) / float(x))) for x, y in zip(a, b)]
            if all(f == 1 for f in factor):
                break
            down = Downsample(factor=factor)
            h = _digest(h, down.digest())
            # a pyramid level keeps its chunks, as a stored one does
            finer = _fused_stage(finer, [down], self.cache, f"downsample:{h}", len(self.levels), self.padding, keep_chunks=True)
            stages = [finer]
            self.levels.append(self._chain(finer, post, h, len(self.levels), stages)[0])
            self.stages.append(stages)

    def _padded(self, h: str) -> str:
        """Stage hashes after the source: zero padding changes what ops make at the edges
        (edge padding, the default, leaves the hashes as they always were)."""
        return h if self.padding == "edge" else _digest(h, f"padding={self.padding}")

    def _raw(self, raw: Source, lvl_i: int, chunk_shape, cache_source: bool) -> tuple[ChunkedSource, str]:
        """Stage 0: a source level, re-chunked to the pipeline's chunks and (optionally) cached."""
        cs = tuple(chunk_shape) if chunk_shape else raw.info.chunk_shape
        if len(cs) < raw.info.ndim:  # spatial chunks given for a source with leading axes
            cs = raw.info.chunk_shape[: raw.info.ndim - len(cs)] + cs
        h = _digest(raw.cache_key(), lvl_i, cs)
        stage = ChunkedSource(
            raw.info.with_(chunk_shape=cs),
            lambda idx, raw=raw, cs=cs: raw.read(raw.info.with_(chunk_shape=cs).chunk_box(idx)),
            self.cache if cache_source else None,
            f"raw:{h}",
            self.keep_source,
        )
        stage.reads = raw, stage.chunk_box
        return stage, h

    def _chain(
        self, stage: ChunkedSource, ops: Sequence[Op], h: str, level: int, stages: list[ChunkedSource] | None = None
    ) -> tuple[ChunkedSource, str]:
        """``ops`` after ``stage`` on output level ``level``, in segments: one ends at an op
        with cache=True (its output is memoized) or at the end, and an op that changes the
        grid starts one. An op with slots is a segment of its own, so only it holds a slot;
        so is one with an overlap, whose blocks are blended into its chunks. Each segment is
        one fused stage, appended to ``stages`` if given."""
        segments: list[list[Op]] = []
        current: list[Op] = []
        info = stage.info
        for op in ops:
            nxt = op.output_info(info)
            alone = op.slots or _has_overlap(op)
            if current and (_changes_grid(info, nxt) or alone):
                segments.append(current)
                current = []
            current.append(op)
            info = nxt
            if op.cached or alone:
                segments.append(current)
                current = []
        if current:
            segments.append(current)
        for seg in segments:
            for op in seg:
                h = _digest(h, op.digest())
            cache = self.cache if seg[-1].cached else None
            stage = _fused_stage(stage, seg, cache, f"{seg[-1].name}:{h}", level, self.padding, blocks_cache=self.cache)
            if stages is not None:
                stages.append(stage)
        return stage, h

    @classmethod
    def from_spec(
        cls,
        spec: PipelineSpec | dict,
        *,
        cache: LRUCache | None = None,
        source_cache_bytes: int = 0,
    ) -> Pipeline:
        from chunkmirage.sources import open_source

        spec = spec if isinstance(spec, PipelineSpec) else PipelineSpec.model_validate(spec)
        cache = cache if cache is not None else LRUCache()  # the stages' and the source's
        src = open_source(
            spec.source,
            cache_bytes=source_cache_bytes,
            cache=cache,
            voxel_size=spec.voxel_size,
            units=spec.units,
            axes=spec.axes,
            translation=spec.translation,
            axes_order=spec.axes_order,
            kind=spec.kind,
        )
        if spec.select:
            src = select_axes(src, spec.select)
        if spec.levels is not None:
            src = keep_levels(src, spec.levels)
        return cls(
            src,
            spec.ops,
            cache=cache,
            chunk_shape=spec.chunk_shape,
            cache_source=spec.cache_source,
            keep_source=spec.keep_source,
            spec=spec,
            padding=spec.padding,
            input_level=spec.input_level,
            level_rtol=spec.level_rtol,
            coarse=spec.coarse,
        )

    def rebuilt(self) -> Pipeline:
        """This pipeline built again on the same source, cache and settings, with its ops'
        ``cache_token`` read anew: stages whose external state changed get new keys."""
        return type(self)(self.source, self.ops, cache=self.cache, spec=self.spec, **self._options)

    @property
    def num_levels(self) -> int:
        return len(self.levels)

    def info(self, level: int = 0) -> ArrayInfo:
        return self.levels[level].info

    def chunk(self, level: int, index: Sequence[int]) -> np.ndarray:
        """Compute (or fetch cached) output chunk ``index`` at scale ``level``."""
        return self.levels[level].chunk(index)

    def read(self, level: int, box: Box) -> np.ndarray:
        return self.levels[level].read(box)

    def plan(self, level: int, box: Box) -> list[dict]:
        """What reading ``box`` of level ``level`` would compute, computing nothing: per
        stage, from the first to the output, the chunks the read takes from it (``chunks``),
        those its cache holds now (``held``) and those it would compute (``compute``), whose
        inputs are what the stage before is asked for; an overlapping op's blocks are a
        stage of their own (``blocks:``). Through ``dataset://`` the walk goes on into the
        named dataset's stages; it stops at a source that is not a stage (a stored array, a
        ``warp://`` whose reads depend on its field's values), whose ``reads`` are the boxes
        it would be read over. A stage that keeps no chunks computes each as often as it is
        read; ``compute`` counts them once."""
        steps: list[dict] = []
        src: Source = self.levels[level]
        boxes = [box.clip(src.info.shape)]
        while isinstance(src, ChunkedSource):
            needed: set[tuple[int, ...]] = set()
            for b in boxes:
                needed.update(src.covering(b))
            held = {idx for idx in needed if src.in_cache(idx)}
            todo = sorted(needed - held)
            steps.append({"stage": src.cache_key(), "keeps": src.cached, "chunks": len(needed),
                          "held": len(held), "compute": len(todo)})
            if src.reads is None or not todo:
                return steps[::-1]
            src, box_of = src.reads
            boxes = [b for b in (box_of(idx).clip(src.info.shape) for idx in todo) if not b.empty]
        steps.append({"source": src.cache_key(), "reads": len(boxes)})
        return steps[::-1]

    def digest(self) -> str:
        return hashlib.sha1("|".join(lvl.cache_key() for lvl in self.levels).encode()).hexdigest()[
            :12
        ]
