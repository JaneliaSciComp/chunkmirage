"""The cache's folder (``DiskCache``): kept between runs, and shared by processes that each
compute a chunk once among them; and a worker filling it from what a server is asked for."""

import io
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from starlette.testclient import TestClient

from chunkmirage import workers
from chunkmirage.cache import DiskCache, LRUCache
from chunkmirage.core import ArrayInfo
from chunkmirage.server import DatasetRegistry, create_app
from chunkmirage.sources.base import ChunkedSource

INFO = ArrayInfo((32, 32, 32), np.uint8, (8, 8, 8), (1, 1, 1), ("nm",) * 3, ("z", "y", "x"))
SPEC = {
    "source": "synthetic://blobs?shape=32,32,32&chunk=16,16,16&seed=3",
    "ops": [{"op": "gaussian", "sigma": 1, "cache": True}],
}


def stage(folder, compute, keep=True):
    return ChunkedSource(INFO, compute, LRUCache(disk=DiskCache(str(folder))), "stage", keep)


def test_a_kept_stage_is_read_back_by_another_process(tmp_path):
    calls = []

    def compute(idx):
        calls.append(idx)
        return np.full((8, 8, 8), 7, np.uint8)

    assert stage(tmp_path, compute).chunk((1, 0, 0))[0, 0, 0] == 7
    again = stage(tmp_path, compute)  # its memory empty, as a restart's or another machine's
    assert again.elsewhere((1, 0, 0)) and not again.elsewhere((2, 0, 0))
    assert again.chunk((1, 0, 0))[0, 0, 0] == 7
    assert len(calls) == 1
    # a stage not marked to keep writes nothing
    stage(tmp_path / "other", compute, keep=False).chunk((0, 0, 0))
    assert not os.path.exists(tmp_path / "other" / "chunks")


def test_processes_sharing_a_folder_compute_a_chunk_once(tmp_path):
    calls = []

    def compute(idx):
        calls.append(idx)
        time.sleep(0.3)
        return np.full((8, 8, 8), 3, np.uint8)

    stages = [stage(tmp_path, compute) for _ in range(4)]  # four caches, one folder
    with ThreadPoolExecutor(4) as ex:
        out = list(ex.map(lambda s: s.chunk((0, 0, 0)), stages))
    assert len(calls) == 1 and all(o[0, 0, 0] == 3 for o in out)
    assert not [f for _, _, fs in os.walk(tmp_path) for f in fs if f.endswith((".claim", ".tmp"))]


def test_a_claim_left_behind_is_taken_over_and_a_failure_frees_it(tmp_path):
    disk = DiskCache(str(tmp_path), stale=0.2)
    path = disk._chunk_path(("s", (0,)))
    assert disk._claim(path)  # a process that died holding it
    t = time.perf_counter()
    assert disk.compute(("s", (0,)), lambda: np.ones(3))[0] == 1
    assert 0.2 <= time.perf_counter() - t < 5 and disk.taken_over == 1

    def bad():
        raise RuntimeError("boom")

    try:
        disk.compute(("s", (1,)), bad)
    except RuntimeError:
        pass
    assert disk.compute(("s", (1,)), lambda: np.zeros(3)).shape == (3,)


def test_an_object_is_made_once_and_the_folder_is_bounded(tmp_path):
    made = []
    a, b = DiskCache(str(tmp_path)), DiskCache(str(tmp_path))
    assert a.remember("solve", ("k", 1), lambda: made.append(1) or {"x": 1}) == {"x": 1}
    assert b.remember("solve", ("k", 1), lambda: made.append(1) or {"x": 2}) == {"x": 1}
    assert len(made) == 1
    a.put(("old", (0,)), np.zeros(100_000))
    os.utime(os.path.dirname(a._chunk_path(("old", (0,)))), (1, 1))
    a.put(("new", (0,)), np.arange(100_000))
    a.max_bytes = os.path.getsize(a._chunk_path(("new", (0,)))) + 10
    assert a.evict() == 1
    assert a.get(("old", (0,))) is None and a.get(("new", (0,))) is not None


def test_around_follows_the_axes_a_view_spreads_over():
    got = workers.around([(3, 1, 1), (3, 1, 2)], (8, 4, 4), 1)
    assert {i for d, i in got if d == 0} == {(3, 1, 1), (3, 1, 2)}
    assert all(i[0] == 3 and i[1] == 1 for _, i in got)  # along x only: the others did not vary
    assert {i[2] for _, i in got} == {0, 1, 2, 3}


def test_a_worker_computes_what_the_server_is_asked_for(tmp_path, monkeypatch):
    front = DatasetRegistry(LRUCache(disk=DiskCache(str(tmp_path))))
    front.add("d", SPEC)
    client = TestClient(create_app(front))
    for i in range(2):  # asked for, as a request records it, but not computed yet
        front.wanted.add("d", 0, (0, 0, i))
    wanted = client.get("/api/wanted").json()
    assert sorted(c[2] for c in wanted["chunks"]) == [[0, 0, 0], [0, 0, 1]]
    monkeypatch.setattr(
        workers.urllib.request, "urlopen", lambda *a, **k: io.BytesIO(json.dumps(wanted).encode())
    )
    helper = DatasetRegistry(LRUCache(disk=DiskCache(str(tmp_path))))
    stop = threading.Event()
    t = threading.Thread(target=workers.work, args=("http://front", helper), kwargs={"stop": stop, "poll": 0.05})
    t.start()
    for _ in range(100):
        if helper.cache.disk.written >= 2:
            break
        time.sleep(0.05)
    stop.set()
    t.join(5)
    assert helper.get("d").digest() == front.get("d").digest()
    assert helper.cache.disk.written == 2
    # the server finds what the worker computed
    assert client.get("/d/zarr/s0/0.0.0").status_code == 200
    assert front.cache.disk.read == 1 and front.cache.disk.written == 0


def test_an_idle_worker_does_what_a_source_offers_to_prepare(tmp_path, monkeypatch):
    front = DatasetRegistry(LRUCache(disk=DiskCache(str(tmp_path))))
    front.add("d", SPEC)
    wanted = TestClient(create_app(front)).get("/api/wanted").json()  # the dataset, nothing asked for
    monkeypatch.setattr(
        workers.urllib.request, "urlopen", lambda *a, **k: io.BytesIO(json.dumps(wanted).encode())
    )
    helper = DatasetRegistry(LRUCache(disk=DiskCache(str(tmp_path))))
    made = []
    add = helper.add

    def added(name, spec):
        p = add(name, spec)
        p.source.prepare = lambda: [(("fit", i), lambda i=i: made.append(i)) for i in range(3)]
        return p

    helper.add = added
    helper.cache.disk.put(("fit", 1), np.zeros(1))  # made already, by anyone: not made again
    stop = threading.Event()
    t = threading.Thread(target=workers.work, args=("http://front", helper), kwargs={"stop": stop, "poll": 0.05})
    t.start()
    for _ in range(100):
        if len(made) >= 2:
            break
        time.sleep(0.05)
    time.sleep(0.2)
    stop.set()
    t.join(5)
    assert sorted(made) == [0, 2]


def test_a_helped_process_claims_a_few_chunks_at_a_time_and_a_source_stage_can_be_kept(tmp_path):
    disk = DiskCache(str(tmp_path), at_once=1)
    disk.helped()
    started = threading.Event()
    go = threading.Event()

    def slow():
        started.set()
        go.wait(5)
        return np.ones(3)

    with ThreadPoolExecutor(2) as ex:
        a = ex.submit(disk.compute, ("s", (0,)), slow)
        started.wait(5)
        b = ex.submit(disk.compute, ("s", (1,)), lambda: np.zeros(3))
        time.sleep(0.3)
        assert not disk.has_or_claimed(("s", (1,)))  # waiting its turn, unclaimed: another may take it
        DiskCache(str(tmp_path)).put(("s", (1,)), np.full(3, 7.0))  # and another does
        assert b.result(5)[0] == 7
        go.set()
        assert a.result(5)[0] == 1

    reg = DatasetRegistry(LRUCache(disk=DiskCache(str(tmp_path / "k"))))
    p = reg.add("d", {"source": SPEC["source"], "keep_source": True})
    p.chunk(0, (0, 0, 0))
    assert reg.cache.disk.written == 1 and p.levels[0].elsewhere((0, 0, 0))


def test_a_chunk_with_a_turn_computes_its_inputs_and_a_task_is_taken_by_one(tmp_path):
    disk = DiskCache(str(tmp_path), at_once=1)
    disk.helped()
    # the one turn is held by the outer chunk: its input is computed under it, not waited for
    out = disk.compute(("outer", (0,)), lambda: disk.compute(("inner", (0,)), lambda: np.ones(2)) + 1)
    assert out[0] == 2
    other = DiskCache(str(tmp_path))
    assert disk.take(("d", 0, (1, 2))) and not other.take(("d", 0, (1, 2)))
    disk.give_back(("d", 0, (1, 2)))
    assert other.take(("d", 0, (1, 2)))
