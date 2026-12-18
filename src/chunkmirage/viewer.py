"""python-neuroglancer integration: a viewer whose layers track a ``DatasetRegistry``.

Why this exists
---------------
Neuroglancer caches chunks by URL and has no "refetch" signal. chunkmirage embeds the
pipeline digest in every source URL, so a change of pipeline is a change of URL. With the
``neuroglancer`` Python package we control the viewer state from Python: when a dataset is
edited we swap that layer's source URL inside a state transaction. Neuroglancer refetches
that layer and nothing else, and the camera, other layers and shader settings are preserved.

The client code can be the bundled build or the one hosted at
``https://neuroglancer-demo.appspot.com`` (``client="appspot"``); the Python server proxies
it so the page still runs on localhost and state sync works.
"""

from __future__ import annotations

import itertools
import logging
import threading
import time
import zlib
from collections.abc import Mapping

from chunkmirage.neuroglancer import (
    _SPATIAL,
    DEFAULT_VIEWER,
    dimensions,
    fit_scales,
    global_dimensions,
    is_segmentation,
    metres,
    source_url,
)
from chunkmirage.pipeline import Pipeline, PipelineSpec
from chunkmirage.server import DatasetRegistry

log = logging.getLogger(__name__)
_SCHEMES = {"n5": "n5", "zarr": "zarr2", "zarr3": "zarr3", "precomputed": "precomputed"}
#: the annotation layer ``computing`` draws its boxes in
COMPUTING = "computing"
#: a tile's states, and how bright its box is in each (its colour scaled, opaque, so boxes
#: sharing an edge draw it no brighter): what is being made, bright; what waits, faint
STATES = {"computing": 1.0, "recomputing": 1.0, "waiting": 0.5, "not yet updated": 0.35, "not asked for yet": 0.25}
#: one colour per dataset, in the registry's order: bright on a dark view, apart from each
#: other, and neither red nor green, the colours two images compared are usually shown in
PALETTE = ("#ffd400", "#00e5ff", "#ff4fd8", "#ff8c1a", "#b388ff", "#ffffff", "#4f9dff", "#d9b38c")


def _dim(color: str, brightness: float) -> str:
    rgb = (int(color[i : i + 2], 16) for i in (1, 3, 5))
    return "#" + "".join(f"{round(c * brightness):02x}" for c in rgb)


def _corners(info, box) -> tuple[dict[str, float], dict[str, float]] | None:
    """``box``'s corners in nanometres by spatial axis name, as Neuroglancer places voxels
    (voxel ``i`` from ``i`` to ``i + 1`` times the voxel size, after the translation)."""
    lo, hi = {}, {}
    for i, axis in enumerate(info.axes):
        if axis in _SPATIAL:
            nm = metres(info.units[i]) * 1e9
            lo[axis] = (box.start[i] * info.voxel_size[i] + info.translation[i]) * nm
            hi[axis] = (box.stop[i] * info.voxel_size[i] + info.translation[i]) * nm
    return (lo, hi) if lo else None


def _overlap(a, b) -> bool:
    common = a[0].keys() & b[0].keys()
    return bool(common) and all(a[0][k] < b[1][k] and b[0][k] < a[1][k] for k in common)


def _spatial(info, index) -> tuple:
    return tuple(int(i) for i, axis in zip(index, info.axes) if axis in _SPATIAL)


def _in_view(p: Pipeline, view: Mapping, render_scale: float = 1.0) -> list[tuple[int, tuple[int, ...]]]:
    """The tiles of ``p`` a Neuroglancer view draws, as (level, chunk index): the chunks its
    planes cut within the screen, at each level Neuroglancer draws, from the coarsest down
    to the first whose voxels along the displayed axes are all within a screen pixel
    (Neuroglancer's ``filterVisibleSources``). Other than spatial axes are at index 0: the
    tile stands for all of them."""
    display = view["display"]

    def sizes(info) -> list[float]:
        return [info.voxel_size[info.axes.index(a)] * metres(info.units[info.axes.index(a)])
                for a in display if a in info.axes]

    target = view["pixel"] * 1.1 * render_scale
    smallest = sizes(p.levels[0].info)
    chosen: list[int] = []
    prev = None
    for level in range(len(p.levels) - 1, -1, -1):
        size = sizes(p.levels[level].info)
        if prev is not None and not any(abs(target - s) < abs(target - q) and s < 1.01 * q for s, q in zip(size, prev)):
            break
        chosen.append(level)
        if not any(s > target and s > 1.01 * m for s, m in zip(size, smallest)):
            break
        prev = size

    def chunks(info, i: int, lo: float, hi: float) -> range:
        to = metres(info.units[i])
        lo, hi = ((x / to - info.translation[i]) / info.voxel_size[i] for x in (lo, hi))
        if hi < 0 or lo >= info.shape[i]:
            return range(0)
        cs = info.chunk_shape[i]
        return range(max(int(lo // cs), 0), min(int(hi // cs), -(-info.shape[i] // cs) - 1) + 1)

    out: dict[tuple, None] = {}
    for level in chosen:
        info = p.levels[level].info
        for axes, half in view["planes"]:
            spans = []
            for i, axis in enumerate(info.axes):
                if axis not in _SPATIAL or axis not in view["at"]:
                    spans.append(range(1))
                    continue
                at = view["at"][axis]
                e = half[axes.index(axis)] if axis in axes else 0.0
                spans.append(chunks(info, i, at - e, at + e))
            for index in itertools.product(*spans):
                out[(level, index)] = None
    return list(out)


def view_tiles(registry: DatasetRegistry, names, view: Mapping) -> list[tuple[str, int, tuple[int, ...]]]:
    """``(name, level, index)`` of the tiles of the datasets ``names`` in ``view`` (as
    ``tile_states`` takes one), the coarsest levels first and, within a level, those nearest
    the position first."""
    at = {k: v * 1e9 for k, v in view["at"].items()}
    tiles = []
    for name in names:
        p = registry.get(name)
        if p is None:
            continue
        for level, index in _in_view(p, view, (view.get("render_scale") or {}).get(name, 1.0)):
            c = _corners(p.levels[level].info, p.levels[level].chunk_box(index))
            if c is not None:
                far = sum(((c[0][k] + c[1][k]) / 2 - at[k]) ** 2 for k in c[0] if k in at)
                tiles.append((-level, far, name, level, index))
    tiles.sort(key=lambda t: t[:2])
    return [t[2:] for t in tiles]


def tell_wanted(registry: DatasetRegistry, names, view: Mapping) -> int:
    """Put the tiles of the datasets ``names`` in ``view`` (as ``tile_states`` takes one) on
    ``registry.wanted``, the list workers take chunks from (``chunkmirage.workers``), as if a
    client had asked for them. A browser asks a server for a few chunks at a time (six over
    HTTP/1.1), so on a new view workers would otherwise see only those few and wait for the
    rest as the browser does; told the whole view, they start on all of it at once. The
    coarsest levels and those nearest the position go on last, as the newest, which workers
    take first. Returns how many."""
    tiles = view_tiles(registry, names, view)
    for name, level, index in reversed(tiles):
        registry.wanted.add(name, level, index)
    return len(tiles)


def tile_states(
    registry: DatasetRegistry,
    names=None,
    min_seconds: float = 0.0,
    changed: Mapping[str, float] | None = None,
    window: float = 60.0,
    stale_for: float = 120.0,
    view: Mapping | None = None,
    most: int = 1500,
) -> list[dict]:
    """Where the datasets ``names`` (all, if ``None``) are not yet as a client will see them:
    ``{"name", "state", "lo", "hi"}`` per tile, its corners as ``_corners`` gives them.

    - ``waiting``: a client asked for it ``min_seconds`` ago or more, and nothing of it is
      being made yet;
    - ``computing``: asked for, and the dataset is making chunks there, at any stage;
      ``recomputing`` when it was served before at an older pipeline digest;
    - ``not yet updated``: served at an older digest in the ``window`` seconds before the
      dataset last changed (``changed``: name to ``time.monotonic()``), and not asked for
      since; the finest level such tiles were served at only, as a viewer showed them, and
      for ``stale_for`` seconds after the change: a tile the view has left is never asked
      for again.
    - ``not asked for yet``: in ``view`` and not served as the dataset is now, nor asked
      for: queued in the browser, which sends a server a few requests at a time. One the
      dataset is making chunks at all the same (computed ahead of its request) is
      ``computing``. ``view``
      is what a Neuroglancer viewer shows: ``at``, its position in metres by spatial axis;
      ``pixel``, a screen pixel in metres; ``display``, its displayed axes; ``planes``, the
      cross-sections shown, each ``((axis across, axis down), (half width, half height))``
      in metres; and ``render_scale`` by name (Neuroglancer's ``crossSectionRenderScale``,
      1 if not given). The coarsest levels first, nearest the position first, ``most`` at
      most.

    Each also has its ``level`` and chunk ``index``."""
    open_, served = registry.tiles.snapshot()
    now = time.monotonic()
    want = None if names is None else set(names)
    digests: dict[str, str] = {}
    busy: dict[str, list] = {}

    def made(name: str, p: Pipeline) -> list:
        if name not in busy:
            busy[name] = [
                c
                for stages in p.stages
                for stage in stages
                for index, _ in stage.computing()
                if (c := _corners(stage.info, stage.chunk_box(index)))
            ]
        return busy[name]

    def pipeline(name: str) -> Pipeline | None:
        p = registry.get(name) if want is None or name in want else None
        if p is not None and name not in digests:
            digests[name] = p.digest()
        return p

    out = []
    for (name, level, index), seconds in open_.items():
        p = pipeline(name)
        if p is None or seconds < min_seconds or level >= len(p.levels):
            continue
        c = _corners(p.levels[level].info, p.levels[level].chunk_box(index))
        if c is None:
            continue
        if any(_overlap(c, b) for b in made(name, p)):
            before = served.get((name, level, index))
            state = "recomputing" if before is not None and before[0] != digests[name] else "computing"
        else:
            state = "waiting"
        out.append({"name": name, "level": level, "index": index, "state": state, "lo": c[0], "hi": c[1]})
    stale: dict[str, list] = {}
    for (name, level, index), (digest, when) in served.items():
        p = pipeline(name)
        at = (changed or {}).get(name)
        if (p is None or at is None or (name, level, index) in open_ or digest == digests[name]
                or when < at - window or now - at > stale_for):
            continue
        stale.setdefault(name, []).append((level, index))
    for name, tiles in stale.items():
        p = registry.get(name)
        if view is not None:
            # of a view known, only the tiles it draws now: one it has left (zoomed out of, or
            # another plane) is never asked for again, and its box would stay with nothing old under it
            infos = [lv.info for lv in p.levels]
            drawn = {(level, _spatial(infos[level], index))
                     for level, index in _in_view(p, view, (view.get("render_scale") or {}).get(name, 1.0))}
            tiles = [(level, index) for level, index in tiles
                     if level < len(infos) and (level, _spatial(infos[level], index)) in drawn]
            if not tiles:
                continue
        finest = min(level for level, _ in tiles)
        for level, index in tiles:
            if level == finest and level < len(p.levels):
                c = _corners(p.levels[level].info, p.levels[level].chunk_box(index))
                if c is not None:
                    out.append({"name": name, "level": level, "index": index, "state": "not yet updated",
                                "lo": c[0], "hi": c[1]})
    if view is None:
        return out
    queued = []
    for name in want if want is not None else [n for n, _ in registry.items()]:
        p = pipeline(name)
        if p is None:
            continue
        infos = [lv.info for lv in p.levels]
        asked = {(level, _spatial(infos[level], index)) for (n, level, index) in open_
                 if n == name and level < len(infos)}
        asked |= {(level, _spatial(infos[level], index)) for (n, level, index), (digest, _) in served.items()
                  if n == name and digest == digests[name] and level < len(infos)}
        asked |= {(t["level"], _spatial(infos[t["level"]], t["index"])) for t in out if t["name"] == name}
        for level, index in _in_view(p, view, (view.get("render_scale") or {}).get(name, 1.0)):
            if (level, _spatial(infos[level], index)) in asked:
                continue
            c = _corners(infos[level], p.levels[level].chunk_box(index))
            if c is not None:
                # made ahead of the request for it (``Viewer``'s ``compute_view``): under way
                state = "computing" if any(_overlap(c, b) for b in made(name, p)) else "not asked for yet"
                queued.append({"name": name, "level": level, "index": index, "state": state,
                               "lo": c[0], "hi": c[1]})
    at = {k: v * 1e9 for k, v in view["at"].items()}

    def far(t: dict) -> float:
        return sum(((t["lo"][k] + t["hi"][k]) / 2 - at[k]) ** 2 for k in t["lo"] if k in at)

    queued.sort(key=lambda t: (-t["level"], far(t)))
    return out + queued[:most]


class Viewer:
    """A live Neuroglancer viewer bound to a registry.

    Args:
        registry: the registry the ASGI app serves (edits through REST or Python propagate).
        public_url: base URL clients use for chunk requests, e.g. ``http://localhost:8000``.
        format: which frontend the layers read from.
        client: ``"bundled"`` (default), ``"appspot"``, or a URL of a Neuroglancer build.
        bind_address / port: where the python-neuroglancer server listens. Use
            ``"0.0.0.0"`` to let other machines on the network open the viewer.
        public_host: host to put in the viewer URL (e.g. the machine's LAN IP).
        computing: show which tiles of the layers shown are not yet as they will be: each
            one waiting this many seconds or more, being computed, recomputed after a
            change, not yet asked for again since one, or in view and not yet asked for at
            all (``tile_states``), as a box in an annotation layer named ``computing``,
            coloured by dataset (``PALETTE``, in the registry's order), bright while being
            made and fainter the further it is from that, its dataset and state on
            hovering. ``tiles_now`` counts them per dataset, for a key. ``None`` (the
            default): not shown. Half a second keeps quick ones from flickering.

    ``queued``: with ``computing``, also box the tiles in view the browser has not asked for
    yet (``not asked for yet``); off by default, as a fresh view is boxed all over. The
    ``queued`` attribute turns it on and off; datasets named in the ``unboxed`` attribute (a
    set) are left out of the boxes, as for ones only read from storage. ``share_view``: put
    the tiles of the layers shown on the
    registry's list of chunks wanted (``tell_wanted``) whenever the view moves, and again every
    10 seconds while it stays, so workers helping the server (``chunkmirage work``) start on a
    new view whole rather than a few chunks at a time as the browser asks. The ``share_view``
    attribute turns it on and off. ``compute_view``: compute the tiles in view here, that many
    at a time, as soon as the view moves, rather than as the browser asks for them, six at a
    time: a source that computes many chunks' work together, in batches,
    gets the whole view at once, and the browser's requests find the chunks made or
    under way. Tiles of a view left before they started are dropped. 0 (the default): off; the
    ``compute_view`` attribute changes it. ``viewport`` is the viewer's size on screen in
    pixels, which says which tiles are in view; a page showing the viewer can keep it up to
    date. Too big only adds boxes off screen.
    """

    def __init__(
        self,
        registry: DatasetRegistry,
        public_url: str,
        *,
        format: str = "zarr3",
        client: str = "bundled",
        bind_address: str = "127.0.0.1",
        port: int = 0,
        public_host: str | None = None,
        computing: float | None = None,
        queued: bool = False,
        share_view: bool = False,
        compute_view: int = 0,
    ):
        import neuroglancer

        if client == "appspot":
            neuroglancer.set_static_content_source(url=DEFAULT_VIEWER)
        elif client not in (None, "bundled"):
            neuroglancer.set_static_content_source(url=client)
        neuroglancer.set_server_bind_address(bind_address, port)
        self._ng = neuroglancer
        self.registry = registry
        self.public_url = public_url.rstrip("/")
        self.format = format
        self._renames: dict[str, dict[str, str]] = {}
        self.viewer = neuroglancer.Viewer()
        self.public_host = public_host
        self._lock = threading.Lock()
        self._changed: dict[str, float] = {}  # name -> when its dataset last changed
        self._unsubscribe = registry.subscribe(self._on_change)
        registry.viewer_url = self.url
        self.sync()
        self._stop = threading.Event()
        #: per dataset with tiles not yet as they will be: its colour and how many in each state
        self.tiles_now: list[dict] = []
        self.viewport: tuple[float, float] = (1920.0, 1080.0)
        self.queued = queued
        #: datasets whose tiles are never boxed nor counted (stored ones, only read)
        self.unboxed: set[str] = set()
        if computing is not None:
            threading.Thread(target=self._watch_computing, args=(float(computing),), daemon=True,
                             name="chunkmirage-computing").start()
        #: put the tiles in view on the wanted list (``share_view``); can be changed at any time
        self.share_view = share_view
        #: compute the tiles in view here, this many at a time (``compute_view``); 0: off
        self.compute_view = int(compute_view)
        self._view_round = 0  # the view being computed: tiles of an older one are dropped
        self._view_pool = None
        self._made_ahead: set = set()  # (name, digest, level, index) computed by compute_view
        threading.Thread(target=self._share_view, daemon=True, name="chunkmirage-share-view").start()

    # --- public -----------------------------------------------------------------------
    @property
    def url(self) -> str:
        """Viewer URL; the host is replaced by ``public_host`` when one was given, so the
        link works from other machines even though python-neuroglancer reports the bind
        address or FQDN."""
        url = str(self.viewer)
        if self.public_host:
            from urllib.parse import urlsplit, urlunsplit

            parts = urlsplit(url)
            netloc = f"{self.public_host}:{parts.port}" if parts.port else self.public_host
            url = urlunsplit(parts._replace(netloc=netloc))
        return url

    def hosted_link(self, viewer: str = DEFAULT_VIEWER) -> str:
        """The current state as a link to a hosted Neuroglancer (appspot by default). It
        does not follow later edits, but opens in any browser that can reach the chunk
        URLs, with no python server needed."""
        return self._ng.to_url(self.viewer.state, prefix=viewer.rstrip("/") + "/")

    def rename_dimensions(self, name: str, rename: Mapping[str, str]) -> None:
        """Show dataset ``name`` with some of its Neuroglancer dimensions renamed, e.g.
        ``{"c'": "c^"}`` to make the channel axis a shader channel (``getDataValue(i)``)
        or ``{"t": "t'"}`` to make time local to the layer. Kept across edits, and
        rebuilt from the dataset's current axes each time. zarr formats only."""
        if self.format not in ("zarr", "zarr3"):
            raise ValueError(f"renaming dimensions needs a zarr format, not {self.format!r}")
        self._renames[name] = dict(rename)
        self.sync({name: self.registry.get(name)})

    def set_ops(self, name: str, ops: list[dict]) -> Pipeline:
        """Convenience: replace the ops of dataset ``name`` keeping its source and settings."""
        p = self.registry.get(name)
        if p is None or p.spec is None:
            raise KeyError(f"{name!r} is not a spec-defined dataset")
        spec = p.spec.model_copy(update={"ops": ops})
        return self.registry.add(name, spec)

    def set_spec(self, name: str, spec: PipelineSpec | dict) -> Pipeline:
        return self.registry.add(name, spec)

    def set_dimensions(self, name: str) -> None:
        """Take the viewer's dimensions, position and display axes from dataset ``name``
        (by default they come from the first dataset by name), e.g. the one with a ``t``
        axis of frames."""
        with self._lock, self.viewer.txn() as s:
            self._set_dimensions(s, self.registry.get(name))

    def sync(self, names: Mapping[str, Pipeline | None] | None = None) -> None:
        """Make layers match the registry (all datasets, or just ``names``)."""
        items = dict(self.registry.items()) if names is None else dict(names)
        with self._lock, self.viewer.txn() as s:
            if names is None and len(s.dimensions.names) == 0 and items:
                first = next(p for p in items.values() if p is not None)
                self._set_dimensions(s, first)
            for name, p in items.items():
                if p is None:
                    if name in s.layers:
                        del s.layers[name]
                    continue
                shader = getattr(p.source, "shader", None)
                if shader:  # a source that says how to show its channels: they are the shader's
                    self._renames.setdefault(name, {"c'": "c^"})
                url = self._source(name, p)
                if name in s.layers:
                    s.layers[name].source = url
                    if shader:
                        s.layers[name].shader = shader
                elif is_segmentation(p):
                    layer = self._ng.SegmentationLayer(source=url)
                    if p.ops and p.ops[-1].name == "threshold":
                        layer.segments = [int(getattr(p.ops[-1], "value", 1))]
                        layer.selected_alpha = 0.4
                        layer.not_selected_alpha = 0
                    s.layers[name] = layer
                else:
                    s.layers[name] = self._ng.ImageLayer(
                        source=url, **({"shader": shader} if shader else {})
                    )
                # a dataset with a mesh spec: its surface too, from the mesh frontend
                mesh = f"{name} mesh"
                if p.spec is not None and p.spec.mesh is not None:
                    murl = source_url(self.public_url, name, "mesh", "precomputed", p.digest())
                    if mesh in s.layers:
                        s.layers[mesh].source = murl
                    else:
                        s.layers[mesh] = self._ng.SegmentationLayer(source=murl, segments=[1])
                elif mesh in s.layers:
                    del s.layers[mesh]

    def close(self) -> None:
        self._stop.set()
        self._view_round += 1
        if self._view_pool is not None:
            self._view_pool.shutdown(wait=False, cancel_futures=True)
        self._unsubscribe()
        if self.registry.viewer_url == self.url:
            self.registry.viewer_url = None

    # --- internals ----------------------------------------------------------------------
    def color(self, name: str) -> str:
        """Dataset ``name``'s colour in the ``computing`` layer: by its place in the registry."""
        names = [n for n, _ in self.registry.items()]
        i = names.index(name) if name in names else zlib.crc32(name.encode())
        return PALETTE[i % len(PALETTE)]

    def _watch_computing(self, min_seconds: float, period: float = 0.5, linger: float = 1.0) -> None:
        """Every ``period`` seconds, the tiles of the layers shown that are not yet as they
        will be. A box stays at least ``linger`` seconds, and the ``computing`` layer is
        redrawn only when its boxes change, at most once per ``linger``: each redraw sends
        the viewer every box again, which it shows as a flash. Nothing is drawn, nor counted
        in ``tiles_now``, while the ``computing`` layer is hidden."""
        seen: dict[str, list] = {}  # box id -> [tile, first seen, last seen]
        shown, drawn = None, 0.0
        while not self._stop.wait(period):
            try:
                state = self.viewer.state
                if COMPUTING in state.layers and not state.layers[COMPUTING].visible:
                    self.tiles_now = []
                    continue
                names = [layer.name for layer in state.layers
                         if layer.name != COMPUTING and layer.visible and layer.name not in self.unboxed]
                # tiles made ahead of their request (compute_view) are never asked for while they
                # are made: only the view says they are under way, so it is given then too
                ahead = self.queued or self.compute_view
                tiles = tile_states(self.registry, names, min_seconds, self._changed, view=self._view(state) if ahead else None)
                if not self.queued:
                    tiles = [t for t in tiles if t["state"] != "not asked for yet"]
                counts: dict[str, dict] = {}
                for t in tiles:
                    entry = counts.setdefault(t["name"], {"name": t["name"], "color": self.color(t["name"])} | dict.fromkeys(STATES, 0))
                    entry[t["state"]] += 1
                self.tiles_now = list(counts.values())
                now = time.monotonic()
                for t in tiles:
                    key = f"{zlib.crc32(repr((t['name'], t['level'], t['index'], t['state'])).encode()):08x}"
                    entry = seen.setdefault(key, [t, now, now])
                    entry[0], entry[2] = t, now
                for key in [k for k, (_, first, last) in seen.items() if last < now and now - first >= linger]:
                    del seen[key]
                ids = sorted(seen)
                if ids == shown and (not ids or COMPUTING in state.layers):
                    continue
                if now - drawn < linger:
                    continue
                with self._lock, self.viewer.txn() as s:
                    self._draw_computing(s, [(key, seen[key][0]) for key in ids])
                shown, drawn = ids, now
            except Exception:  # never the end of the watch: the next round tries again
                log.debug("drawing the tiles under way failed", exc_info=True)

    def _share_view(self, period: float = 0.5, again: float = 10.0) -> None:
        """Every ``period`` seconds, the layers shown's tiles in view on the wanted list when
        the view or a dataset changed, or ``again`` seconds after they last went on (it keeps
        what was asked for that many seconds; ``Wanted``)."""
        last, told = None, 0.0
        while not self._stop.wait(period):
            if not self.share_view and not self.compute_view:
                last = None
                continue
            try:
                state = self.viewer.state
                view = self._view(state)
                if view is None:
                    continue
                names = [layer.name for layer in state.layers if layer.name != COMPUTING and layer.visible]
                pipelines = [(n, self.registry.get(n)) for n in names]
                key = repr((view, [(n, p.digest()) for n, p in pipelines if p is not None]))
                now = time.monotonic()
                if key == last and now - told < again:
                    continue
                shown = [n for n, p in pipelines if p is not None]
                if self.share_view:
                    tell_wanted(self.registry, shown, view)
                if self.compute_view and key != last:
                    self._compute_view(view_tiles(self.registry, shown, view))
                last, told = key, now
            except Exception:  # never the end of the watch: the next round tries again
                log.debug("telling workers the view failed", exc_info=True)

    def view_ready(self) -> list[dict]:
        """How much of the view is made: per dataset shown (but the ``unboxed``), its
        ``name`` and ``color``, the ``total`` of its tiles in view and how many are ``ready``:
        served as the dataset is now, in its cache, or made here ahead of its request
        (``compute_view``). Empty for
        a view that cannot be followed."""
        state = self.viewer.state
        view = self._view(state)
        if view is None:
            return []
        _, served = self.registry.tiles.snapshot()
        out = []
        for layer in state.layers:
            name = layer.name
            p = self.registry.get(name) if layer.visible and name not in self.unboxed else None
            if p is None:
                continue
            digest = p.digest()
            tiles = view_tiles(self.registry, [name], view)
            ready = sum(
                1 for _, level, index in tiles
                if served.get((name, level, index), (None,))[0] == digest or p.levels[level].in_cache(index)
                or (name, digest, level, index) in self._made_ahead
            )
            out.append({"name": name, "color": self.color(name), "total": len(tiles), "ready": ready})
        return out

    def _compute_view(self, tiles) -> None:
        """Start on ``tiles`` here, ``compute_view`` at a time, in the order given; those of
        the view before that have not started are dropped."""
        from concurrent.futures import ThreadPoolExecutor

        if self._view_pool is None or self._view_pool._max_workers != self.compute_view:
            if self._view_pool is not None:
                self._view_pool.shutdown(wait=False, cancel_futures=True)
            self._view_pool = ThreadPoolExecutor(self.compute_view, thread_name_prefix="chunkmirage-view")
        self._view_round += 1
        mine = self._view_round

        def one(name, level, index):
            p = self.registry.get(name)
            if mine != self._view_round or p is None or level >= len(p.levels):
                return
            try:
                p.chunk(level, index)
                if len(self._made_ahead) > 100_000:
                    self._made_ahead.clear()
                self._made_ahead.add((name, p.digest(), level, index))
            except Exception:  # the request for it reports it
                log.debug("computing %s level %d chunk %s ahead failed", name, level, index, exc_info=True)

        for name, level, index in tiles:
            p = self.registry.get(name)
            if p is not None and not p.levels[level].in_cache(index):
                self._view_pool.submit(one, name, level, index)

    def _view(self, s) -> dict | None:
        """What the viewer shows now, as ``tile_states`` takes it: ``None`` for a view it
        cannot follow (rotated, or displaying other than space)."""
        dims = s.dimensions
        if not dims.names or s.cross_section_scale is None:
            return None
        names, scales, units = list(dims.names), [float(x) for x in dims.scales], list(dims.units)
        display = list(s.display_dimensions) or [n for n in names if n in _SPATIAL][:3]
        q = s.cross_section_orientation
        if not display or any(d not in _SPATIAL for d in display) or (
                q is not None and abs(abs(float(q[3])) - 1) > 1e-6):
            return None
        at = {n: float(x) * sc * metres(u) for n, x, sc, u in zip(names, s.position, scales, units) if n in _SPATIAL}
        pixel = float(s.cross_section_scale) * min(sc * (metres(u) if n in _SPATIAL else 1)
                                                   for n, sc, u in zip(names, scales, units))
        d0, d1, d2 = (display + [None, None])[:3]
        planes = {"xy": (d0, d1), "xz": (d0, d2), "yz": (d2, d1)}  # (across, down), as Neuroglancer lays them
        w, h = self.viewport
        try:  # the layer panel beside the data takes its width from them
            side = s.selected_layer
            if side.visible:
                w = max(w - float(side.size or 290), 1.0)
        except Exception:  # noqa: BLE001 - a client without one
            pass
        kind = getattr(s.layout, "type", None)
        if kind in planes:
            shown = [(planes[kind], w, h)]
        elif kind in ("xy-3d", "xz-3d", "yz-3d"):
            shown = [(planes[kind[:2]], w / 2, h)]
        elif kind in ("4panel", "4panel-alt"):
            shown = [(axes, w / 2, h / 2) for axes in planes.values()]
        elif kind == "3d":
            shown = []
        else:  # a layout of several viewers: any plane, at any size up to the whole
            shown = [(axes, w, h) for axes in planes.values()]
        render_scale = {}
        for layer in s.layers:
            value = getattr(layer.layer, "cross_section_render_scale", None)
            if value is not None:
                render_scale[layer.name] = float(value)
        return {"at": at, "pixel": pixel, "display": display, "render_scale": render_scale,
                "planes": [(axes, (a * pixel / 2, b * pixel / 2)) for axes, a, b in shown if None not in axes]}

    def _draw_computing(self, s, tiles: list[tuple[str, dict]]) -> None:
        """The ``computing`` layer's boxes: ``(id, tile)`` each, the id kept while the tile
        is in the same state, so the viewer keeps that box."""
        ng = self._ng
        names = [n for n in s.dimensions.names if n in _SPATIAL]
        if not names:
            return
        if COMPUTING not in s.layers:
            if not tiles:
                return
            s.layers[COMPUTING] = ng.LocalAnnotationLayer(
                dimensions=ng.CoordinateSpace(names=names, units=["m"] * len(names), scales=[1e-9] * len(names)),
                annotation_properties=[ng.AnnotationPropertySpec(id="color", type="rgb", default="#ffd400")],
                shader="void main() { setColor(prop_color()); }",
            )
        layer = s.layers[COMPUTING].layer
        layer.annotations = [
            ng.AxisAlignedBoundingBoxAnnotation(
                id=key,
                point_a=[t["lo"][n] for n in names],
                point_b=[t["hi"][n] for n in names],
                description=f"{t['name']}: {t['state']}",
                props=[_dim(self.color(t["name"]), STATES[t["state"]])],
            )
            for key, t in tiles
            if all(n in t["lo"] for n in names)
        ]

    def _on_change(self, name: str, pipeline: Pipeline | None) -> None:
        self._changed[name] = time.monotonic()
        self.sync({name: pipeline})

    def _source(self, name: str, p: Pipeline):
        url = source_url(self.public_url, name, self.format, _SCHEMES[self.format], p.digest())
        rename = self._renames.get(name)
        if not rename:
            return url
        dims = {rename.get(n, n): v for n, v in dimensions(p.info(0)).items()}
        space = self._ng.CoordinateSpace(
            names=list(dims),
            units=[u for _, u in dims.values()],
            scales=[v for v, _ in dims.values()],
        )
        transform = self._ng.CoordinateSpaceTransform(output_dimensions=space)
        return self._ng.LayerDataSource(url=url, transform=transform)

    def _set_dimensions(self, s, p: Pipeline) -> None:
        dims, position, display = global_dimensions(p.info(0))
        s.dimensions = self._ng.CoordinateSpace(
            names=list(dims),
            units=[u for _, u in dims.values()],
            scales=[v for v, _ in dims.values()],
        )
        s.position = position
        s.display_dimensions = display
        s.cross_section_scale, s.projection_scale = fit_scales(p.info(0), dims, display)
