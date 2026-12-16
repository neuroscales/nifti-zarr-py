"""Single-pass, bounded-memory writer for a 3D array and its pyramid.

Ported from linc-convert (``linc_convert/utils/io/zarr/stream_pyramid.py``,
lincbrain/linc-convert#112, same author) and adapted to plain zarr-python.

Frames are pushed along the first (z) axis in order. Each pyramid level keeps
a buffer of one write unit along z, so peak memory is roughly
``4 * unit_z * Y * X * itemsize`` for level 0 plus a geometric tail for the
coarser levels, independent of the volume size.

Pyramid: 2x windowed mean, excess voxels trimmed, factor 1 along singleton
or ``no_pyramid_axis`` dimensions, mean cast back to the input dtype
(integers: floor for unsigned, truncation toward zero for signed). Level
``l`` voxel ``i`` covers base voxels ``[i * 2**l, (i + 1) * 2**l)`` along each
halved axis, i.e. a moving window of size 2 (``pyramid_aligns=2`` in
`write_ome_metadata`).

Two sinks write a level:

* `ShardAppendSink` (sharded zarr v3, local store). Inner chunks are
  compressed by a thread pool and appended to their shard file as soon as a
  chunk-thick z slab is available; the shard index is written when the shard
  is complete. Shards can be as large as the level (one shard per level)
  without read-modify-write. Shard files are written as ``<key>.partial`` and
  renamed when complete.
* `ZarrApiSink` (anything else). Whole shards (or chunks) are written through
  the array API by a thread pool; the write unit is one shard along z.
"""

from __future__ import annotations

import logging
import math
import os
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Callable, Iterator, Optional, Sequence, Union

import numpy as np
import zarr

logger = logging.getLogger(__name__)

MAX_UINT_64 = 2**64 - 1


def _round_up(n: int, multiple: int) -> int:
    return -(-int(n) // int(multiple)) * int(multiple)


def _crc32c(data: bytes) -> int:
    """CRC-32C (Castagnoli), as used by zarr's crc32c codec."""
    try:
        import crc32c
    except ImportError:
        import google_crc32c

        return google_crc32c.value(data)
    return crc32c.crc32c(data)


# --------------------------------------------------------------------------
# pyramid geometry
# --------------------------------------------------------------------------
def next_level_shape(
    prev: Sequence[int], no_pyramid_axis: Optional[int] = None
) -> list[int]:
    """Halve every axis (floor, min 1) except `no_pyramid_axis`."""
    return [n if i == no_pyramid_axis else max(1, n // 2)
            for i, n in enumerate(prev)]


def level_shapes(
    shape: Sequence[int],
    chunk: Sequence[int],
    levels: int = -1,
    no_pyramid_axis: Optional[int] = None,
) -> list[list[int]]:
    """Shapes of all levels (level 0 first).

    With ``levels=-1``, keep halving until every pyramid axis fits in one
    chunk (the same count as `nii2zarr`'s default:
    ``ceil(log2(max(shape / chunk))) + 1`` levels in total).
    """
    if levels == -1:
        ratios = [s / c for i, (s, c) in enumerate(zip(shape, chunk))
                  if i != no_pyramid_axis]
        levels = max(1, int(math.ceil(math.log2(max(max(ratios), 1)))) + 1)
    shapes = [list(shape)]
    for _ in range(1, levels):
        nxt = next_level_shape(shapes[-1], no_pyramid_axis)
        if nxt == shapes[-1]:
            break
        shapes.append(nxt)
    return shapes


# --------------------------------------------------------------------------
# downsampling
# --------------------------------------------------------------------------
def _downsample(block: np.ndarray, factors: Sequence[int]) -> np.ndarray:
    """Mean over non-overlapping windows, trimming excess voxels.

    Integer data uses exact integer arithmetic: floor for unsigned types,
    truncation toward zero for signed types (as a float -> int cast would).
    """
    dtype = block.dtype
    out_shape = [s // f for s, f in zip(block.shape, factors)]
    block = block[tuple(slice(0, o * f) for o, f in zip(out_shape, factors))]
    integer = np.issubdtype(dtype, np.integer)
    if integer and np.issubdtype(dtype, np.unsignedinteger) and dtype.itemsize <= 2:
        acc_dtype = np.uint32  # 8 * 65535 fits
    elif integer:
        acc_dtype = np.int64
    elif np.issubdtype(dtype, np.complexfloating):
        acc_dtype = np.complex128
    else:
        acc_dtype = np.float64
    acc = None
    count = 0
    for dz in range(factors[0]):
        for dy in range(factors[1]):
            for dx in range(factors[2]):
                part = block[dz:: factors[0], dy:: factors[1], dx:: factors[2]]
                if acc is None:
                    acc = part.astype(acc_dtype)
                else:
                    acc += part
                count += 1
    if integer:
        if np.issubdtype(dtype, np.signedinteger):
            out = np.sign(acc) * (np.abs(acc) // count)
        else:
            out = acc // count
    else:
        out = acc / count
    return out.astype(dtype)


def _downsample_parallel(
    block: np.ndarray,
    factors: Sequence[int],
    pool: Optional[ThreadPoolExecutor],
    band_bytes: int = 2**24,
) -> np.ndarray:
    """`_downsample` in y-bands, so temporaries stay ~`band_bytes` each."""
    out_shape = [s // f for s, f in zip(block.shape, factors)]
    ny_out = out_shape[1]
    row_bytes = block.nbytes // max(block.shape[1], 1) * factors[1]
    nbands = max(1, min(ny_out, int(np.ceil(row_bytes * ny_out / band_bytes))))
    if pool is not None:
        nbands = max(nbands, min(pool._max_workers, ny_out))
    if nbands <= 1:
        return _downsample(block, factors)
    out = np.empty(out_shape, dtype=block.dtype)
    edges = np.linspace(0, ny_out, nbands + 1).astype(int)

    def band(i: int) -> None:
        o0, o1 = edges[i], edges[i + 1]
        out[:, o0:o1] = _downsample(
            block[:, o0 * factors[1]: o1 * factors[1]], factors
        )

    if pool is None:
        for i in range(nbands):
            band(i)
    else:
        list(pool.map(band, range(nbands)))
    return out


# --------------------------------------------------------------------------
# sinks
# --------------------------------------------------------------------------
class ZarrApiSink:
    """Write whole shards (or chunks) of one level through the array API."""

    def __init__(self, arr: zarr.Array, slab_depth: Optional[int] = None) -> None:
        self.arr = arr
        self.unit = tuple(int(u) for u in (arr.shards or arr.chunks))
        self.unit_z = _round_up(slab_depth or self.unit[0], self.unit[0])

    def write(
        self, z0: int, data: np.ndarray, pool: Optional[ThreadPoolExecutor]
    ) -> None:
        """Write `data` at z offset `z0`, one shard/chunk tile per task."""
        z1 = z0 + data.shape[0]
        if pool is None:
            self.arr[z0:z1] = data
            return
        _, uy, ux = self.unit
        ny, nx = data.shape[1:]
        tiles = [(y0, min(y0 + uy, ny), x0, min(x0 + ux, nx))
                 for y0 in range(0, ny, uy) for x0 in range(0, nx, ux)]

        def put(tile: tuple[int, int, int, int]) -> None:
            y0, y1, x0, x1 = tile
            self.arr[z0:z1, y0:y1, x0:x1] = data[:, y0:y1, x0:x1]

        list(pool.map(put, tiles))

    def close(self) -> None:
        """Nothing to flush."""

    def abort(self) -> None:
        """Nothing to clean up."""


def _inner_encoder(arr: zarr.Array) -> Optional[Callable[[np.ndarray], bytes]]:
    """Return a numpy->bytes encoder matching the shard's inner codecs.

    Supports ``[bytes, blosc|zstd|gzip]`` inner codecs with a
    ``[bytes, crc32c]`` index at the end of the shard; None otherwise.
    """
    import zarr.codecs as zc

    codecs = getattr(arr.metadata, "codecs", None)
    if not codecs or len(codecs) != 1 or not isinstance(codecs[0], zc.ShardingCodec):
        return None
    shard_codec = codecs[0]
    location = getattr(shard_codec.index_location, "value", shard_codec.index_location)
    if location != "end":
        return None
    idx = list(shard_codec.index_codecs)
    if not (len(idx) == 2 and isinstance(idx[0], zc.BytesCodec)
            and isinstance(idx[1], zc.Crc32cCodec)):
        return None
    inner = list(shard_codec.codecs)
    if not inner or not isinstance(inner[0], zc.BytesCodec):
        return None
    endian = getattr(inner[0].endian, "value", inner[0].endian)
    steps: list[Callable[[bytes], bytes]] = []
    for c in inner[1:]:
        if isinstance(c, zc.BloscCodec):
            steps.append(c._blosc_codec.encode)
        elif isinstance(c, zc.ZstdCodec):
            import numcodecs

            steps.append(numcodecs.Zstd(level=c.level, checksum=c.checksum).encode)
        elif isinstance(c, zc.GzipCodec):
            import numcodecs

            steps.append(numcodecs.GZip(level=c.level).encode)
        else:
            return None
    target = np.dtype(arr.dtype).newbyteorder(
        "<" if endian in (None, "little") else ">")

    def encode(chunk: np.ndarray) -> bytes:
        buf = np.ascontiguousarray(chunk, dtype=target)
        for step in steps:
            buf = step(buf)
        return bytes(buf)

    return encode


class ShardAppendSink:
    """Stream inner chunks of one level into append-only shard files.

    Each `write` takes a slab of whole inner chunks along z. Its chunks are
    split into ~4 groups per thread and compressed by the shared pool while
    the caller moves on; the previous slab is then committed: offsets are
    assigned in chunk order (so output bytes do not depend on scheduling)
    and the bytes are appended by a dedicated I/O thread. At most `inflight`
    batches of compressed bytes wait for the disk.

    The caller must not modify a slab until the next `write` (or `close`)
    returns.
    """

    def __init__(
        self,
        arr: zarr.Array,
        encode: Callable[[np.ndarray], bytes],
        slab_depth: Optional[int] = None,
        inflight: int = 2,
    ) -> None:
        self.encode = encode
        self.shape = tuple(int(s) for s in arr.shape)
        self.chunk = tuple(int(c) for c in arr.chunks)
        self.shard = tuple(int(s) for s in arr.shards)
        self.unit_z = _round_up(slab_depth or self.chunk[0], self.chunk[0])
        self.cps = tuple(s // c for s, c in zip(self.shard, self.chunk))
        self.fill = arr.metadata.fill_value
        self.dtype = np.dtype(arr.dtype)
        self.root = os.path.join(_local_root(arr.store), arr.path)
        self.key = arr.metadata.chunk_key_encoding.encode_chunk_key
        self._open: dict[tuple[int, int], dict] = {}
        self._shard_z: Optional[int] = None
        self._queued: deque = deque()
        self._io = ThreadPoolExecutor(1)
        self._inflight: list[list] = []
        self._max_inflight = max(1, inflight)

    # ------------------------------------------------------------- helpers
    def _shard_state(self, sz: int, sy: int, sx: int) -> dict:
        st = self._open.get((sy, sx))
        if st is None:
            path = os.path.join(self.root, self.key((sz, sy, sx)))
            st = dict(
                path=path,
                fh=None,
                offset=0,
                index=np.full(self.cps + (2,), MAX_UINT_64, dtype="<u8"),
            )
            self._open[(sy, sx)] = st
        return st

    @staticmethod
    def _append(st: dict, data: bytes) -> None:
        if st["fh"] is None:
            os.makedirs(os.path.dirname(st["path"]), exist_ok=True)
            st["fh"] = open(st["path"] + ".partial", "wb")
        st["fh"].write(data)

    @staticmethod
    def _seal(states: list[dict]) -> None:
        for st in states:
            if st["fh"] is None:
                os.makedirs(os.path.dirname(st["path"]), exist_ok=True)
                st["fh"] = open(st["path"] + ".partial", "wb")
            index = st["index"].tobytes()
            st["fh"].write(index)
            st["fh"].write(np.uint32(_crc32c(index)).tobytes())
            st["fh"].close()
            os.replace(st["path"] + ".partial", st["path"])

    def _throttle(self, keep: int) -> None:
        while len(self._inflight) > keep:
            for fut in self._inflight.pop(0):
                fut.result()

    def _encode_group(
        self, data: np.ndarray, coords: list[tuple[int, int, int]]
    ) -> list[tuple[int, int, int, bytes]]:
        cz, cy, cx = full = self.chunk
        out = []
        for dz, y0, x0 in coords:
            block = data[dz:dz + cz, y0:y0 + cy, x0:x0 + cx]
            if block.shape != full:
                padded = np.full(full, self.fill, dtype=self.dtype)
                padded[: block.shape[0], : block.shape[1], : block.shape[2]] = block
                block = padded
            if self.fill == 0 and not block.any():
                continue  # like zarr-python's write_empty_chunks=False
            if self.fill != 0 and np.all(block == self.fill):
                continue
            out.append((dz, y0, x0, self.encode(block)))
        return out

    # ---------------------------------------------------------------- API
    def write(
        self, z0: int, data: np.ndarray, pool: Optional[ThreadPoolExecutor]
    ) -> None:
        """Queue slab `data` (at `z0`) for compression; commit earlier slabs."""
        cz = self.chunk[0]
        if z0 % cz:
            raise RuntimeError("Appends must be aligned on inner chunks")
        i, n = 0, data.shape[0]
        while i < n:
            zs = z0 + i
            k = min(n - i, (zs // self.shard[0] + 1) * self.shard[0] - zs)
            self._submit(zs, data[i:i + k], pool)
            i += k
        while len(self._queued) > 1:
            self._commit()

    def _submit(
        self, z0: int, data: np.ndarray, pool: Optional[ThreadPoolExecutor]
    ) -> None:
        cz, cy, cx = self.chunk
        ny, nx = self.shape[1:]
        coords = [(dz, y0, x0) for dz in range(0, data.shape[0], cz)
                  for y0 in range(0, ny, cy) for x0 in range(0, nx, cx)]
        workers = pool._max_workers if pool is not None else 1
        size = max(1, -(-len(coords) // (4 * workers)))
        groups = [coords[i:i + size] for i in range(0, len(coords), size)]
        if pool is None:
            futs = [_resolved(self._encode_group(data, g)) for g in groups]
        else:
            futs = [pool.submit(self._encode_group, data, g) for g in groups]
        self._queued.append((z0, data.shape[0], futs))

    def _commit(self) -> None:
        z0, n, futs = self._queued.popleft()
        cz, cy, cx = self.chunk
        sz = z0 // self.shard[0]
        if self._shard_z is not None and sz != self._shard_z:
            self._finalize()
        self._shard_z = sz
        pending: dict[tuple[int, int], list[bytes]] = {}
        for fut in futs:
            for dz, y0, x0, buf in fut.result():
                iz = ((z0 + dz) % self.shard[0]) // cz
                sy, iy = y0 // self.shard[1], (y0 % self.shard[1]) // cy
                sx, ix = x0 // self.shard[2], (x0 % self.shard[2]) // cx
                st = self._shard_state(sz, sy, sx)
                st["index"][iz, iy, ix] = (st["offset"], len(buf))
                st["offset"] += len(buf)
                pending.setdefault((sy, sx), []).append(buf)
        self._inflight.append([
            self._io.submit(self._append, self._open[key], b"".join(bufs))
            for key, bufs in pending.items()
        ])
        self._throttle(self._max_inflight)
        if z0 + n >= min((sz + 1) * self.shard[0], self.shape[0]):
            self._finalize()

    def _finalize(self) -> None:
        if self._open:
            self._inflight.append(
                [self._io.submit(self._seal, list(self._open.values()))])
        self._open = {}
        self._shard_z = None

    def close(self) -> None:
        """Commit queued slabs, finalize open shards and wait for all writes."""
        while self._queued:
            self._commit()
        self._finalize()
        self._throttle(0)
        self._io.shutdown()

    def abort(self) -> None:
        """Stop the I/O thread without publishing incomplete shards."""
        for _, _, futs in self._queued:
            for fut in futs:
                fut.cancel()
        self._queued.clear()
        self._io.shutdown(wait=True, cancel_futures=True)


def _resolved(value: object) -> Future:
    fut: Future = Future()
    fut.set_result(value)
    return fut


def _local_root(store) -> Optional[str]:
    """Local directory backing `store`, or None if it is not local.

    Handles zarr's `LocalStore` and an `FsspecStore` on the local filesystem
    (which is what `nii2zarr` opens for a path).
    """
    name = type(store).__name__
    if name == "LocalStore":
        return str(store.root)
    if name == "FsspecStore":
        fs = getattr(store, "fs", None)
        protocol = getattr(fs, "protocol", None)
        protocols = (protocol,) if isinstance(protocol, str) else tuple(protocol or ())
        if fs is not None and ({"file", "local"} & set(protocols)):
            return str(store.path)
        # async wrapper around a local filesystem
        inner = getattr(fs, "fs", None) or getattr(fs, "sync_fs", None)
        inner_p = getattr(inner, "protocol", None)
        inner_p = (inner_p,) if isinstance(inner_p, str) else tuple(inner_p or ())
        if inner is not None and ({"file", "local"} & set(inner_p)):
            return str(store.path)
    return None


def make_sink(
    arr: zarr.Array, append: Optional[bool] = None,
    slab_depth: Optional[int] = None,
) -> Union[ShardAppendSink, ZarrApiSink]:
    """Pick `ShardAppendSink` when possible (or forced), else `ZarrApiSink`."""
    encode = None
    if append is not False and getattr(arr, "shards", None):
        if _local_root(arr.store) is not None:
            encode = _inner_encoder(arr)
    if encode is None:
        if append:
            raise ValueError("Append-only shard writing is not supported for "
                             "this array (needs sharded zarr v3, local store).")
        return ZarrApiSink(arr, slab_depth)
    return ShardAppendSink(arr, encode, slab_depth)


# --------------------------------------------------------------------------
# memory planning
# --------------------------------------------------------------------------
# Calibrated in linc-convert on 1200x1800 uint16 frames: with 16-32 threads
# and 128-slice slabs, peak RSS was 3.0-3.9 GB.
BASE_BYTES = 512 * 2**20
THREAD_BYTES = 25 * 2**20


def estimate_memory(
    shape: Sequence[int], itemsize: int, slab_depth: int, tile: Sequence[int],
    workers: int,
) -> int:
    """Rough peak memory (bytes) of `StreamingPyramidWriter`."""
    slab = slab_depth * shape[1] * shape[2] * itemsize
    per_thread = THREAD_BYTES + 3 * int(np.prod(tile)) * itemsize
    return int(BASE_BYTES + 4 * slab + workers * per_thread)


def plan_for_memory(
    max_bytes: int, shape: Sequence[int], itemsize: int, native_z: int,
    tile: Sequence[int], max_workers: int, max_depth: int = 256,
) -> tuple[int, int]:
    """(workers, slab_depth) that fit `max_bytes`.

    Keep as many workers as possible, then double the slab depth up to
    `max_depth` while the estimate still fits.
    """
    def fits(depth: int, workers: int) -> bool:
        return estimate_memory(shape, itemsize, depth, tile, workers) <= max_bytes

    workers = next((w for w in range(max_workers, 0, -1) if fits(native_z, w)), 0)
    if not workers:
        need = estimate_memory(shape, itemsize, native_z, tile, 1)
        raise MemoryError(
            f"Need ~{need / 2**30:.1f} GiB even with one worker; use a smaller "
            f"chunk/shard along z (current {native_z}) or allow more memory.")
    depth = native_z
    while depth * 2 <= max_depth and fits(depth * 2, workers):
        depth *= 2
    return workers, depth


# --------------------------------------------------------------------------
# writer
# --------------------------------------------------------------------------
ShardSpec = Union[None, str, Sequence[int]]


def _level_shards(
    shape: Sequence[int], chunk: Sequence[int], shards: ShardSpec
) -> Optional[tuple[int, ...]]:
    """Shard shape for one level.

    ``None``: no sharding. ``"level"``: one shard covering the level
    (each axis rounded up to the chunk). Sequence: that shard shape, capped
    at the level shape rounded up to the chunk.
    """
    if shards is None:
        return None
    full = tuple(_round_up(s, c) for s, c in zip(shape, chunk))
    if isinstance(shards, str):
        if shards != "level":
            raise ValueError(f"Unknown shard spec {shards!r}")
        return full
    return tuple(min(_round_up(s, c), f) for s, c, f in zip(shards, chunk, full))


class StreamingPyramidWriter:
    """Write a z-stream of frames into level 0 and all pyramid levels at once.

    Parameters
    ----------
    group : zarr.Group
        Output group; arrays "0", "1", ... are created in it.
    shape : (Z, Y, X)
        Level-0 shape.
    dtype : dtype
        On-disk dtype (byte order included).
    array_opts : dict
        Options passed to `group.create_array` (``chunks``, ``compressors``,
        ``serializer``, ``fill_value``, ``dimension_names``, ...), without
        ``shards``.
    shards : None | "level" | (int, int, int)
        Shard spec, see `_level_shards`.
    levels : int
        Number of levels including level 0; -1 for the default.
    """

    def __init__(
        self,
        group: zarr.Group,
        shape: Sequence[int],
        dtype: np.dtype,
        array_opts: dict,
        shards: ShardSpec = "level",
        levels: int = -1,
        no_pyramid_axis: Optional[int] = None,
        max_workers: Optional[int] = None,
        append_shards: Optional[bool] = None,
        slab_depth: Optional[int] = None,
    ) -> None:
        self.dtype = np.dtype(dtype)
        chunk = tuple(int(c) for c in array_opts["chunks"])
        self.shapes = level_shapes(shape, chunk, levels, no_pyramid_axis)
        self.arrays: list[zarr.Array] = []
        for lvl, shp in enumerate(self.shapes):
            opts = dict(array_opts)
            lvl_chunk = tuple(min(c, s) if shards is None else c
                              for c, s in zip(chunk, shp))
            opts["chunks"] = lvl_chunk
            sh = _level_shards(shp, lvl_chunk, shards)
            if sh is not None:
                opts["shards"] = sh
            self.arrays.append(group.create_array(
                str(lvl), shape=tuple(shp), dtype=self.dtype, **opts))
        self.sinks = [make_sink(a, append_shards, slab_depth) for a in self.arrays]
        self.factors = [None] + [
            [1 if (i == no_pyramid_axis or prev[i] == 1) else 2 for i in range(3)]
            for prev in self.shapes[:-1]
        ]
        self.unit = [s.unit_z for s in self.sinks]
        self.fill = [0] * self.nlevels
        self.cursor = [0] * self.nlevels
        self.carry: list[Optional[np.ndarray]] = [None] * self.nlevels
        workers = max(1, int(max_workers or 1))
        self._pool = ThreadPoolExecutor(workers) if workers > 1 else None
        self._ds_pool = (ThreadPoolExecutor(max(2, workers // 4))
                         if workers > 1 else None)
        self._base_bufs = [
            np.empty((self.unit[0], *self.shapes[0][1:]), self.dtype)
            for _ in range(3)
        ]
        self.buf = [
            np.empty((u, *s[1:]), dtype=self.dtype)
            for u, s in zip(self.unit, self.shapes)
        ]
        logger.info(
            "Streaming %d levels with %s, z write units %s, %d thread(s), "
            "buffers %.1f MB",
            self.nlevels, type(self.sinks[0]).__name__, self.unit, workers,
            (sum(b.nbytes for b in self._base_bufs)
             + sum(b.nbytes for b in self.buf)) / 2**20,
        )

    @property
    def nlevels(self) -> int:
        """Number of levels including the base level."""
        return len(self.arrays)

    def base_buffers(self) -> list[np.ndarray]:
        """Three (unit_z, Y, X) buffers to feed `write_frames` in rotation."""
        return self._base_bufs

    # ------------------------------------------------------------------ write
    def _write(self, lvl: int, data: np.ndarray) -> None:
        z0 = self.cursor[lvl]
        if z0 + data.shape[0] > self.shapes[lvl][0]:
            raise RuntimeError(
                f"Level {lvl} overflow: {z0 + data.shape[0]} > {self.shapes[lvl][0]}")
        sink = self.sinks[lvl]
        if isinstance(sink, ShardAppendSink) and not any(
                np.shares_memory(data, b) for b in self._base_bufs):
            data = data.copy()  # staging buffers are reused right away
        sink.write(z0, data, self._pool)
        self.cursor[lvl] = z0 + data.shape[0]

    def _write_and_feed(self, lvl: int, data: np.ndarray) -> None:
        self._write(lvl, data)
        if lvl + 1 < self.nlevels:
            self._feed_next(lvl + 1, data)

    def _push(self, lvl: int, frames: np.ndarray) -> None:
        i = 0
        n = frames.shape[0]
        while i < n:
            k = min(self.unit[lvl] - self.fill[lvl], n - i)
            self.buf[lvl][self.fill[lvl]: self.fill[lvl] + k] = frames[i: i + k]
            self.fill[lvl] += k
            i += k
            if self.fill[lvl] == self.unit[lvl]:
                self._flush(lvl)

    def _flush(self, lvl: int) -> None:
        n = self.fill[lvl]
        if n == 0:
            return
        self._write_and_feed(lvl, self.buf[lvl][:n])
        self.fill[lvl] = 0

    def _feed_next(self, lvl: int, frames: np.ndarray) -> None:
        fz = self.factors[lvl][0]
        if self.carry[lvl] is not None:
            frames = np.concatenate([self.carry[lvl], frames], axis=0)
            self.carry[lvl] = None
        usable = (frames.shape[0] // fz) * fz
        # never produce more slices than the level holds (trimmed odd tail)
        usable = min(usable, (self.shapes[lvl][0] - self.cursor[lvl]
                              - self.fill[lvl]) * fz)
        if usable < frames.shape[0]:
            self.carry[lvl] = frames[usable:].copy()
        if usable > 0:
            self._push(
                lvl,
                _downsample_parallel(frames[:usable], self.factors[lvl],
                                     self._ds_pool),
            )

    # ------------------------------------------------------------------ API
    def write_frames(self, frames: np.ndarray) -> None:
        """Push the next frames (n, Y, X) of the base level, in z order."""
        if tuple(frames.shape[1:]) != tuple(self.shapes[0][1:]):
            raise ValueError(f"Bad frame shape {frames.shape[1:]}")
        last = self.cursor[0] + frames.shape[0] == self.shapes[0][0]
        if self.fill[0] == 0 and (frames.shape[0] == self.unit[0] or last):
            self._write_and_feed(0, frames)
        else:
            self._push(0, frames)

    def close(self) -> None:
        """Flush partial buffers; trailing odd frames are trimmed."""
        try:
            for lvl in range(self.nlevels):
                self._flush(lvl)
            for sink in self.sinks:
                sink.close()
            for lvl, (cur, shp) in enumerate(zip(self.cursor, self.shapes)):
                if cur != shp[0]:
                    raise RuntimeError(
                        f"Level {lvl}: wrote {cur} of {shp[0]} slices")
        finally:
            self.shutdown()

    def shutdown(self) -> None:
        """Release the thread pools."""
        for sink in getattr(self, "sinks", []):
            sink.abort()
        for pool in (self._pool, self._ds_pool):
            if pool is not None:
                pool.shutdown()
        self._pool = self._ds_pool = None


def stream_volume(
    writer: StreamingPyramidWriter,
    read: Callable[[int, int, np.ndarray], np.ndarray],
    progress: Optional[Callable[[int], None]] = None,
) -> None:
    """Drive `writer` from a ``read(start, stop, out) -> frames`` source.

    Reads one base write unit at a time into rotating buffers, prefetching
    the next unit in a background thread while earlier ones are compressed
    and written.
    """
    nz = writer.shapes[0][0]
    unit = writer.unit[0]
    bufs = writer.base_buffers()

    def ranges() -> Iterator[tuple[int, int]]:
        for z0 in range(0, nz, unit):
            yield z0, min(z0 + unit, nz)

    try:
        with ThreadPoolExecutor(1) as io:
            it = ranges()
            nxt = next(it, None)
            fut = io.submit(read, *nxt, bufs[0]) if nxt else None
            k = 0
            while fut is not None:
                data = fut.result()
                nxt = next(it, None)
                fut = io.submit(read, *nxt, bufs[(k + 1) % 3]) if nxt else None
                writer.write_frames(data)
                if progress:
                    progress(data.shape[0])
                k += 1
        writer.close()
    finally:
        writer.shutdown()
