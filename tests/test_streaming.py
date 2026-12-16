"""Tests for the streaming (bounded-memory) nii2zarr path."""
import numpy as np
import nibabel as nib
import pytest
import zarr

from niizarr import nii2zarr, zarr2nii
from niizarr._stream import level_shapes, _downsample


def _oracle(prev: np.ndarray) -> np.ndarray:
    """Independent 2x windowed mean (trimmed), integer floor/trunc."""
    f = [2 if n > 1 else 1 for n in prev.shape]
    out = [n // q for n, q in zip(prev.shape, f)]
    prev = prev[tuple(slice(0, o * q) for o, q in zip(out, f))]
    kind = prev.dtype.kind
    acc = np.zeros(out, np.int64 if kind in "iu" else np.float64)
    for dz in range(f[0]):
        for dy in range(f[1]):
            for dx in range(f[2]):
                acc += prev[dz::f[0], dy::f[1], dx::f[2]]
    c = int(np.prod(f))
    if kind == "u":
        res = acc // c
    elif kind == "i":
        res = np.sign(acc) * (np.abs(acc) // c)
    else:
        res = acc / c
    return res.astype(prev.dtype)


def _make_nifti(tmp_path, shape, dtype, endian="<", qform_only=False, seed=0):
    rng = np.random.default_rng(seed)
    if np.dtype(dtype).kind == "f":
        data = rng.normal(size=shape).astype(dtype)
    else:
        info = np.iinfo(dtype)
        data = rng.integers(max(info.min, -3000), min(info.max, 3000),
                            size=shape, endpoint=True).astype(dtype)
    affine = np.array([[0, 0, 0.5, -10], [-0.4, 0, 0, 5],
                       [0, -0.3, 0, 2], [0, 0, 0, 1]], float)
    img = nib.Nifti1Image(data, affine)
    if qform_only:
        img.header.set_sform(None, code=0)
        img.header.set_qform(affine, code=1)
    if endian == ">":
        img = nib.Nifti1Image(data, affine, img.header.as_byteswapped(">"))
    path = tmp_path / f"vol_{np.dtype(dtype).name}_{endian}.nii.gz"
    nib.save(img, path)
    return path, data


@pytest.mark.parametrize("shape", [(37, 29, 23), (64, 64, 64), (130, 7, 66)])
@pytest.mark.parametrize("dtype", ["uint16", "int16", "float32", "uint8"])
@pytest.mark.parametrize("shard", [None, 32, "level"])
def test_streaming_lossless_and_pyramid(tmp_path, shape, dtype, shard):
    path, data = _make_nifti(tmp_path, shape, dtype)
    out = tmp_path / "out.nii.zarr"
    nii2zarr(str(path), str(out), chunk=16, shard=shard, method="mean",
             streaming=True, workers=3)
    g = zarr.open_group(str(out), mode="r")
    names = sorted((k for k, _ in g.arrays() if k.isdigit()), key=int)
    # level 0 bit-exact (stored z, y, x = NIfTI k, j, i)
    np.testing.assert_array_equal(g["0"][:], data.transpose(2, 1, 0))
    # pyramid = oracle applied level by level
    for i in range(1, len(names)):
        np.testing.assert_array_equal(g[names[i]][:], _oracle(g[names[i - 1]][:]))
    # one shard per level when requested
    if shard == "level":
        for k in names:
            a = g[k]
            assert all(s >= n for s, n in zip(a.shards, a.shape))
    # header round trip
    back = zarr2nii(str(out), level=0)
    np.testing.assert_array_equal(np.asarray(back.dataobj), data)
    np.testing.assert_allclose(back.header.get_best_affine(),
                               nib.load(path).header.get_best_affine(), atol=1e-6)
    assert g.attrs["ome"]["version"] == "0.6"


def test_streaming_level1_affine(tmp_path):
    path, _ = _make_nifti(tmp_path, (40, 30, 20), "int16")
    out = tmp_path / "out.nii.zarr"
    nii2zarr(str(path), str(out), chunk=8, shard="level", method="mean",
             streaming=True, workers=2)
    a0 = nib.load(path).header.get_best_affine()
    s = np.diag([2.0, 2.0, 2.0, 1.0])
    s[:3, 3] = 0.5  # level-1 voxel i is centered on base voxel 2i + 0.5
    b1 = zarr2nii(str(out), level=1)
    np.testing.assert_allclose(b1.header.get_best_affine(), a0 @ s, atol=1e-5)


def test_streaming_big_endian(tmp_path):
    path, data = _make_nifti(tmp_path, (33, 20, 17), "int16", endian=">")
    out = tmp_path / "out.nii.zarr"
    nii2zarr(str(path), str(out), chunk=8, shard="level", method="mean",
             streaming=True, workers=2)
    assert nib.load(path).header.endianness == ">"
    g = zarr.open_group(str(out), mode="r")
    # zarr v3 keeps the byte order in the bytes codec (inside the shard codec)
    inner = g["0"].metadata.codecs[0].codecs[0]
    assert getattr(inner.endian, "value", inner.endian) == "big"
    np.testing.assert_array_equal(g["0"][:], data.transpose(2, 1, 0))


def test_streaming_deterministic_across_workers(tmp_path):
    path, _ = _make_nifti(tmp_path, (50, 41, 36), "uint16")
    outs = []
    for w in (1, 4):
        out = tmp_path / f"out{w}.nii.zarr"
        nii2zarr(str(path), str(out), chunk=16, shard="level", method="mean",
                 streaming=True, workers=w)
        outs.append(out)
    files = sorted(p.relative_to(outs[0]) for p in outs[0].rglob("*")
                   if p.is_file() and p.name != "zarr.json")
    for f in files:
        assert (outs[0] / f).read_bytes() == (outs[1] / f).read_bytes(), f


def test_streaming_requires_mean(tmp_path):
    path, _ = _make_nifti(tmp_path, (16, 16, 16), "uint8")
    with pytest.raises(ValueError, match="method='mean'"):
        nii2zarr(str(path), str(tmp_path / "o.nii.zarr"), streaming=True)


def test_level_shapes_default_count():
    shapes = level_shapes((900, 1100, 1800), (64, 64, 64))
    # ceil(log2(1800 / 64)) + 1 = 6 levels
    assert len(shapes) == 6
    assert shapes[1] == [450, 550, 900]
    assert shapes[-1] == [28, 34, 56]


def test_downsample_signed_truncates_toward_zero():
    block = np.array([-3, -2, -2, -2, -2, -2, -2, -2], np.int16).reshape(2, 2, 2)
    # mean = -17/8 = -2.125 -> -2 (toward zero), not -3 (floor)
    assert _downsample(block, (2, 2, 2)).item() == -2


def test_zarr2nii_level_qform_only(tmp_path):
    """Regression: level > 0 failed when the NIfTI had no sform."""
    path, _ = _make_nifti(tmp_path, (32, 24, 16), "int16", qform_only=True)
    out = tmp_path / "out.nii.zarr"
    nii2zarr(str(path), str(out), chunk=8)  # default (gaussian) path
    b1 = zarr2nii(str(out), level=1)
    assert int(b1.header["sform_code"]) == 0
    assert int(b1.header["qform_code"]) == 1
    zooms0 = nib.load(path).header.get_zooms()[:3]
    np.testing.assert_allclose(b1.header.get_zooms()[:3],
                               np.array(zooms0) * 2, rtol=0.05)


def test_streaming_uses_append_sink_for_local_paths(tmp_path):
    """nii2zarr opens paths through fsspec; the append sink must still apply."""
    import zarr.codecs as zc
    from niizarr._compat import _open_zarr
    from niizarr._stream import StreamingPyramidWriter, ShardAppendSink

    g = _open_zarr(str(tmp_path / "o.zarr"), zarr_format=3)
    opts = {"chunks": (8, 8, 8), "fill_value": 0,
            "compressors": zc.BloscCodec(cname="zstd", clevel=1),
            "dimension_names": ["z", "y", "x"],
            "serializer": zc.BytesCodec(endian="little")}
    w = StreamingPyramidWriter(g, (20, 17, 9), np.dtype("<u2"), opts,
                               shards="level", max_workers=2)
    try:
        assert all(isinstance(s, ShardAppendSink) for s in w.sinks)
    finally:
        w.shutdown()
