from __future__ import annotations

import contextlib
import json
import os
import secrets

import typer

app = typer.Typer(
    help="chunkmirage: spoof chunked array formats over HTTP with live processing.",
    no_args_is_help=True,
)


def _parse_op(text: str) -> dict:
    """``threshold:low=120,high=200`` or JSON ``{"op":"threshold","low":120}``. A python op's
    ``code=@slice.py`` is that file's text (here only: a spec sent to a server reads no file)."""
    text = text.strip()
    if text.startswith("{"):
        spec = json.loads(text)
    else:
        name, _, params = text.partition(":")
        spec = {"op": name}
        for kv in filter(None, params.split(",")):
            k, _, v = kv.partition("=")
            try:
                spec[k] = json.loads(v)
            except json.JSONDecodeError:
                spec[k] = v
    code = spec.get("code")
    # a file's name, not code starting with a decorator (which has more lines)
    if spec.get("op") == "python" and isinstance(code, str) and code.startswith("@") and "\n" not in code:
        path = os.path.expanduser(code[1:])
        try:
            with open(path, encoding="utf-8") as f:
                spec["code"] = f.read()
        except (OSError, UnicodeDecodeError) as e:
            why = getattr(e, "strerror", None) or "not UTF-8 text"
            raise typer.BadParameter(f"code=@{code[1:]}: {why} (in {os.getcwd()})") from None
    return spec


def load_object(ref: str):
    """The object ``module:attribute`` names (``--resolver``)."""
    import importlib

    module, _, attr = ref.partition(":")
    if not module or not attr:
        raise typer.BadParameter(f"{ref!r}: expected module:function")
    return getattr(importlib.import_module(module), attr)


def write_ready_file(path: str, info: dict) -> None:
    """Announce a started server: ``info`` as JSON in ``path``, written whole (a reader never
    sees half of it), or as one line on stdout for ``-``."""
    text = json.dumps(info)
    if path == "-":
        print(text, flush=True)
        return
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w") as f:
        f.write(text + "\n")
    os.replace(tmp, path)


def on_startup(app, callback):
    """``app`` calling ``callback()`` once its startup has completed (ASGI lifespan), under
    any ASGI server. The server's socket is already listening by then (``bind_socket``), so
    a client told the address at that moment is served."""

    async def wrapped(scope, receive, send):
        if scope["type"] != "lifespan":
            return await app(scope, receive, send)

        async def send_and_announce(message):
            await send(message)
            if message["type"] == "lifespan.startup.complete":
                callback()

        return await app(scope, receive, send_and_announce)

    return wrapped


def frontends_for(compressor: str):
    """Every frontend, the zarr v2 and v3 ones compressing chunks with ``compressor``."""
    from chunkmirage.frontends import FRONTENDS, get_frontend

    return {n: get_frontend(n, compressor=compressor) if n in ("zarr", "zarr3") else get_frontend(n) for n in FRONTENDS}


def _cache(cache_gb: float, cache_dir: str | None, cache_dir_gb: float = 0.0):
    """The chunk cache, with the folder its kept stages are shared through if one is given."""
    from chunkmirage.cache import DiskCache, LRUCache

    disk = None
    if cache_dir:
        disk = DiskCache(cache_dir, int(cache_dir_gb * 1024**3) if cache_dir_gb else None)
    return LRUCache(int(cache_gb * 1024**3), disk=disk)


def build_registry(
    source: str,
    name: str,
    ops: list[str],
    chunk: str | None,
    *,
    raw: bool = False,
    cache_gb: float = 2.0,
    source_cache_gb: float = 0.5,
    select: str | None = None,
    mesh: str | None = None,
    axes_order: str = "stored",
    cache_dir: str | None = None,
    cache_dir_gb: float = 0.0,
):
    """Build the registry the CLI serves (separated from `serve` so it can be tested)."""
    from chunkmirage.pipeline import PipelineSpec
    from chunkmirage.server import DatasetRegistry

    chunk_shape = [int(c) for c in chunk.split(",")] if chunk else None
    pinned = None
    if select:
        pinned = {k.strip(): int(v) for k, _, v in (kv.partition("=") for kv in select.split(","))}
    order = [a.strip() for a in axes_order.split(",")] if "," in axes_order else axes_order
    registry = DatasetRegistry(_cache(cache_gb, cache_dir, cache_dir_gb), source_cache_bytes=int(source_cache_gb * 1024**3))
    if raw:
        raw_name = "raw" if name != "raw" else "source"
        registry.add(
            raw_name,
            PipelineSpec(
                source=source, ops=[], chunk_shape=chunk_shape, select=pinned, axes_order=order
            ),
        )
    registry.add(
        name,
        PipelineSpec(
            source=source,
            ops=[_parse_op(o) for o in ops],
            chunk_shape=chunk_shape,
            select=pinned,
            axes_order=order,
            mesh={k: v for k, v in _parse_op(f"mesh:{mesh}").items() if k != "op"}
            if mesh is not None
            else None,
        ),
    )
    return registry


@app.command()
def serve(
    source: str = typer.Argument(
        ...,
        help="zarr/n5/precomputed path or URL (file, s3://, gs://, http(s)://), file.h5::/dataset, "
        "or a synthetic://, scene://, warp://, register://, stitch://, chunksizes://, stack:// or "
        "flip:// URL",
    ),
    name: str = typer.Option("processed", help="dataset name in the served URL"),
    op: list[str] = typer.Option(
        [], "--op", "-o", help="op spec, e.g. threshold:low=120 (repeatable); python:code=@file.py "
        "reads a python op's code from a file"
    ),
    raw: bool = typer.Option(
        True,
        "--raw/--no-raw",
        help="also serve the unprocessed source as 'raw' so it shows as a layer (shares the cache)",
    ),
    chunk: str | None = typer.Option(
        None, help="output chunk shape, e.g. 64,64,64 (default: source chunks)"
    ),
    select: str | None = typer.Option(
        None,
        help="pin non-spatial axes, e.g. c=1,t=0: process that channel of that time point "
        "(ops such as spots need a z, y, x volume)",
    ),
    axes_order: str = typer.Option(
        "stored",
        help="the order a stored array's axes come in: stored, zyx (those named z, y, x last, "
        "for data stored x, y, z) or every axis name, e.g. c,z,y,x",
    ),
    mesh: str | None = typer.Option(
        None,
        help="mesh the result, served at <name>/mesh as Neuroglancer meshes computed when "
        "fetched: kind=surface,threshold=128 (an isosurface) or kind=terrain,exaggeration=2 "
        "(an elevation model), level=N to choose the level; '' for the defaults",
    ),
    host: str = typer.Option("0.0.0.0"),
    port: int | None = typer.Option(
        None,
        help="port to serve on (default: 8000, or the first free one above it; 0: any free one)",
    ),
    ready_file: str | None = typer.Option(
        None,
        "--ready-file",
        help="once the server accepts connections, write JSON with its url, port, pid and "
        "dataset sources to this file ('-': one line on stdout); removed when it exits",
    ),
    https: bool = typer.Option(
        False,
        "--https",
        help="serve https with a self-signed certificate (required for the hosted appspot "
        "viewer to reach a server that is not on localhost)",
    ),
    cert: str | None = typer.Option(
        None, help="certificate file for --https (default: auto-generated)"
    ),
    key: str | None = typer.Option(
        None, help="private key file for --https (default: auto-generated)"
    ),
    public_url: str | None = typer.Option(
        None,
        help="URL clients use to reach this server. Default: this machine's network address "
        "(http(s)://<lan-ip>:<port>) when binding 0.0.0.0 (localhost if it cannot reach itself there), "
        "http(s)://localhost:<port> when binding 127.0.0.1, else the address bound",
    ),
    cache_gb: float = typer.Option(2.0, help="in-process chunk cache size (0: no cache)"),
    cache_dir: str | None = typer.Option(
        None,
        help="a folder where the chunks of cached ops "
        "are kept between runs, and shared with every server and `chunkmirage work` given the "
        "same folder: each chunk is computed by one of them",
    ),
    cache_dir_gb: float = typer.Option(0.0, help="bound on --cache-dir: the stages written longest ago go first (0: none)"),
    compressor: str = typer.Option(
        "blosc",
        help="how zarr v2 and v3 chunks are compressed: blosc (zstd with byte shuffle, the "
        "quickest), zstd, gzip (for clients without blosc, such as Fiji without its native "
        "library) or none",
    ),
    source_cache_gb: float = typer.Option(
        0.5, help="tensorstore's cache of decoded source chunks, shared by every source"
    ),
    viewer: str = typer.Option("https://neuroglancer-demo.appspot.com"),
    format: str = typer.Option("zarr3", help="format used for the printed neuroglancer link"),
    threads: int = typer.Option(
        0,
        help="threads computing chunks (0 = 2 x CPU count, min 40). numpy/scipy/tensorstore "
        "release the GIL, so this is the effective parallelism",
    ),
    device: str = typer.Option(
        "cpu",
        help="where warp:// and scene:// resample: cpu, cuda or cuda:N (CuPy, the cupy "
        "extra), or auto (a GPU if CuPy sees one, else the CPU)",
    ),
    resolver: str | None = typer.Option(
        None,
        help="module:function building the pipeline (a PipelineSpec, dict or Pipeline) for a "
        "dataset name nobody registered, or None; called on the first request for it",
    ),
    token: str | None = typer.Option(
        None,
        envvar="CHUNKMIRAGE_TOKEN",
        help="require this token for /api/* (Authorization: Bearer <token>, or ?token=); "
        "datasets stay open, as viewers send no headers",
    ),
    allow_code: bool = typer.Option(
        False,
        "--allow-code",
        help="let pipelines sent to /api carry python ops: code that runs as you. A token is "
        "generated (in the printed control UI link) unless --token is given",
    ),
    workers: int = typer.Option(
        1,
        help="uvicorn worker processes. Each has its own registry and cache, so live edits "
        "only reach one worker: use for fixed pipelines only",
    ),
    server: str = typer.Option(
        "uvicorn",
        help="ASGI server: 'uvicorn' (HTTP/1.1) or 'hypercorn' (adds HTTP/2 over https; "
        "experimental: verify chunk loading in your browser)",
    ),
    python_viewer: bool = typer.Option(
        False,
        "--python-viewer",
        help="also start a python-neuroglancer viewer whose layers follow live edits",
    ),
    ng_client: str = typer.Option(
        "bundled", help="client build for --python-viewer: 'bundled', 'appspot', or a URL"
    ),
    viewer_host: str | None = typer.Option(
        None, help="bind address for --python-viewer (default: same as --host)"
    ),
    viewer_port: int = typer.Option(0, help="port for --python-viewer (default: random free port)"),
):
    """Serve SOURCE through a pipeline of ops as n5 / zarr / zarr3 / precomputed."""
    from chunkmirage.netutil import bind_socket, public_host_for, serving_address
    from chunkmirage.neuroglancer import source_url, viewer_link
    from chunkmirage.server import create_app

    if allow_code and not token:  # code runs only for whoever holds the token: there is always one
        token = secrets.token_urlsafe(16)
    from chunkmirage import gpu

    gpu.set_device(device)
    registry = build_registry(
        source,
        name,
        op,
        chunk,
        raw=raw,
        cache_gb=cache_gb,
        source_cache_gb=source_cache_gb,
        cache_dir=cache_dir,
        cache_dir_gb=cache_dir_gb,
        select=select,
        mesh=mesh,
        axes_order=axes_order,
    )
    if resolver:
        registry.resolver = load_object(resolver)
    # Bound before any address is printed or announced, so nothing can take the port meanwhile
    sock = bind_socket(host, port)
    bound = sock.getsockname()[1]
    if port is None and bound != 8000:
        typer.echo(f"port:         {bound} (8000 is in use)")
    port = bound
    public_host = public_host_for(host, port)  # the network IP, or localhost where this machine cannot reach it
    address, ssl = serving_address(host, port, https=https, cert=cert, key=key)
    base = (public_url or address).rstrip("/")
    public_url = base
    scheme = {"n5": "n5", "zarr": "zarr2", "zarr3": "zarr3", "precomputed": "precomputed"}[format]
    pipes = dict(registry.items())
    srcs = {n: source_url(base, n, format, scheme, p.digest()) for n, p in pipes.items()}
    for n, s in srcs.items():
        typer.echo(f"source [{n}]: {s}")
    link = viewer_link(pipes, srcs, viewer)
    typer.echo(f"neuroglancer: {link}")
    typer.echo(f"control UI:   {base}/ui{f'?token={token}' if token else ''}")
    typer.echo(f"control API:  {base}/api/datasets/{name}")
    if https and not (cert and key):
        typer.echo(
            f"https:        self-signed certificate ({ssl['ssl_certfile']}). Each browser must "
            f"trust it once: open {base}/ and accept the warning, then load the viewer link."
        )
    if python_viewer:
        from chunkmirage.viewer import Viewer

        v = Viewer(
            registry,
            base,
            format=format,
            client=ng_client,
            bind_address=viewer_host or host,
            port=viewer_port,
            public_host=public_host,
        )
        typer.echo(f"python viewer: {v.url}   (layers follow live edits; camera preserved)")
    n_threads = threads or max(40, 2 * (os.cpu_count() or 4))
    typer.echo(f"threads:      {n_threads} for chunk computation")
    application = create_app(
        registry,
        frontends=frontends_for(compressor),
        public_url=public_url,
        threads=n_threads,
        token=token,
        allow_code=allow_code,
    )
    if ready_file:
        ready = {"url": base, "port": port, "pid": os.getpid(), "datasets": srcs, "neuroglancer": link}
        application = on_startup(application, lambda: write_ready_file(ready_file, ready))
    try:
        _run(application, sock, host, port, ssl, server=server, workers=workers)
    finally:
        if ready_file and ready_file != "-":
            with contextlib.suppress(FileNotFoundError):
                os.remove(ready_file)


def _run(application, sock, host: str, port: int, ssl: dict, *, server: str, workers: int) -> None:
    """Serve ``application`` on the bound ``sock`` with uvicorn or hypercorn."""
    if server != "hypercorn" or workers > 1:
        import uvicorn

        if workers > 1:
            sock.close()
            uvicorn.run(application, host=host, port=port, workers=workers, log_level="info", **ssl)
            return
        from chunkmirage.serving import Server

        tls = (ssl["ssl_certfile"], ssl["ssl_keyfile"]) if ssl else None
        Server(application, sock, ssl=tls).run()  # the public helper, in this thread
        return
    import asyncio

    from hypercorn.asyncio import serve as hypercorn_serve
    from hypercorn.config import Config

    config = Config()
    config.bind = [f"fd://{sock.detach()}"]
    config.accesslog = "-"
    config.errorlog = "-"
    config.access_log_format = '%(h)s - "%(r)s" %(s)s %(b)s'
    if ssl:
        config.certfile = ssl["ssl_certfile"]
        config.keyfile = ssl["ssl_keyfile"]
        config.alpn_protocols = ["h2", "http/1.1"]
    typer.echo(f"server:       hypercorn ({'HTTP/2 + HTTP/1.1' if ssl else 'HTTP/1.1'})")
    asyncio.run(hypercorn_serve(application, config))


@app.command()
def ops():
    """List registered ops and their parameters."""
    from chunkmirage.ops.base import list_ops

    for name, meta in list_ops().items():
        props = meta["schema"].get("properties", {})
        params = ", ".join(f"{k}={v.get('default')!r}" for k, v in props.items())
        typer.echo(f"{name:14s} halo={meta['halo']!s:4s} cache={meta['cache']!s:5s} {params}")
        if meta["doc"]:
            typer.echo(f"{'':14s} {meta['doc'].splitlines()[0]}")


@app.command()
def schema(
    out: str = typer.Option(None, "--out", help="write it to this file instead of printing it"),
):
    """Print the JSON Schema of pipeline specs, ops and register:// parameters."""
    from pathlib import Path

    from chunkmirage.schema import dumps

    if out:
        Path(out).write_text(dumps())
    else:
        typer.echo(dumps(), nl=False)


@app.command()
def materialize(
    source: str = typer.Argument(..., help="what to compute, as for serve"),
    out: str = typer.Argument(..., help="where to write it: a directory, or a file://, gs:// or s3:// URL"),
    op: list[str] = typer.Option([], "--op", "-o", help="op spec, as for serve (repeatable)"),
    format: str = typer.Option("zarr3", help="zarr3 (OME-Zarr 0.5), zarr (zarr v2, OME-Zarr 0.4) or n5"),
    level: list[int] = typer.Option([], "--level", "-l", help="a level to write (repeatable; default every level)"),
    box: str | None = typer.Option(
        None,
        help="the region, in level 0's voxels along the last axes: lo:hi, each comma separated in "
        "C order, e.g. 0,0,0:64,512,512 (every level writes the same region; default all of it)",
    ),
    extent: str = typer.Option(
        "box", help="box: an array of exactly the box, placed where it is; level: its chunks in an "
        "array of the level's whole shape (to write several boxes into one store)",
    ),
    chunk: str | None = typer.Option(None, help="output chunk shape, as for serve"),
    select: str | None = typer.Option(None, help="pin non-spatial axes, as for serve"),
    axes_order: str = typer.Option("stored", help="the order a stored array's axes come in, as for serve"),
    compressor: str | None = typer.Option(None, help="as the format takes it (default: blosc for zarr, gzip for n5)"),
    keep_empty: bool = typer.Option(False, "--keep-empty", help="also write chunks of nothing but zeros"),
    device: str = typer.Option("cpu", help="where warp:// and scene:// resample, as for serve"),
    cache_gb: float = typer.Option(2.0, help="in-process chunk cache size"),
):
    """Compute SOURCE through its ops and write it to OUT as FORMAT serves it, read back as a
    stored dataset of its own."""
    import json
    import time

    from chunkmirage import gpu
    from chunkmirage.core import Box
    from chunkmirage.materialize import materialize as write

    gpu.set_device(device)
    registry = build_registry(
        source, "processed", op, chunk, cache_gb=cache_gb, select=select, axes_order=axes_order
    )
    region = None
    if box:
        lo, _, hi = box.partition(":")
        region = Box(tuple(int(v) for v in lo.split(",")), tuple(int(v) for v in hi.split(",")))
    started = time.perf_counter()

    def report(c):
        typer.echo(f"s{c['level']}: {c['written'] + c['skipped']}/{c['chunks']} chunks", err=True)

    counts = write(
        registry.get("processed"), out, format=format, levels=level or None, box=region,
        extent=extent, compressor=compressor, skip_empty=not keep_empty, progress=report,
    )
    typer.echo(json.dumps({**counts, "seconds": round(time.perf_counter() - started, 1)}))


@app.command()
def inspect(source: str):
    """Print what chunkmirage sees when opening SOURCE."""
    from chunkmirage.sources import open_source

    ms = open_source(source)
    for i, lvl in enumerate(ms.levels):
        info = lvl.info
        typer.echo(
            f"s{i}: shape={info.shape} chunks={info.chunk_shape} dtype={info.dtype} "
            f"voxel_size={info.voxel_size} units={info.units} axes={info.axes}"
        )


@app.command()
def work(
    url: str = typer.Argument(..., help="the server to help, as its clients reach it"),
    cache_dir: str = typer.Option(..., help="the server's --cache-dir: what is computed here is found there"),
    threads: int = typer.Option(8, help="chunks computed at once"),
    ahead: int = typer.Option(2, help="how many chunks around those asked for are computed too"),
    device: str = typer.Option("cpu", help="where warp:// and scene:// resample, as for serve"),
    cache_gb: float = typer.Option(2.0, help="in-process chunk cache size"),
    source_cache_gb: float = typer.Option(0.5, help="tensorstore's cache of decoded source chunks"),
    token: str | None = typer.Option(None, help="the server's --token, if it has one"),
    plugin: list[str] = typer.Option([], help="a module to import first (ops or sources it registers); repeatable"),
):
    """Compute the chunks the server at URL is asked for, and those around them, into the
    folder it shares: one more machine's worth of work, started and stopped at any time."""
    import importlib
    import logging

    from chunkmirage import gpu
    from chunkmirage.server import DatasetRegistry
    from chunkmirage.workers import work as run

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    for module in plugin:
        importlib.import_module(module)
    gpu.set_device(device)
    registry = DatasetRegistry(_cache(cache_gb, cache_dir), source_cache_bytes=int(source_cache_gb * 1024**3))
    typer.echo(f"helping {url} through {cache_dir}")
    try:
        run(url, registry, threads=threads, ahead=ahead, token=token)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    app()
