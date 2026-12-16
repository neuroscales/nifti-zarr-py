[![PyPI](https://badge.fury.io/py/nifti-zarr.svg)](https://pypi.python.org/pypi/nifti-zarr/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.16575942.svg)](https://doi.org/10.5281/zenodo.16575942)

# nifti-zarr-py: Implementation of the NIfTI-Zarr specification in Python

## Installation

```shell
pip install nifti-zarr
```

## Python API

Convert a nifti file to a nifti-zarr storage.

```python
from niizarr import nii2zarr
nii2zarr("path/to/nifti.nii.gz", "s3://path/to/bucket")
```

Convert a nifti-zarr storage to a nifti file.
The pyramid level can be selected with `level=L`, where 0 is the base/finest level.

```python
from niizarr import zarr2nii
zarr2nii("s3://path/to/bucket", "path/to/nifti.nii.gz", level=0)
```

Load a nifti-zarr into a `nibabel.Nifti1Image` object.

```python
from niizarr import zarr2nii
nivol = zarr2nii("s3://path/to/bucket", level=0)
```

## Command Line Interface

### NIfTI to NIfTI-Zarr

```text
usage: nii2zarr [-h]
                [--chunk CHUNK]
                [--unchunk-channels]
                [--unchunk-time]
                [--shard SHARD]
                [--unshard-channels]
                [--unshard-time]
                [--levels LEVELS]
                [--method {gaussian,laplacian}]
                [--fill FILL]
                [--compressor {blosc,zlib}]
                [--label]
                [--no-label]
                [--no-time]
                [--no-pyramid-axis {x,y,z}]
                [--ome-version {auto,0.5,0.6}]
                [--validate]
                [--streaming]
                [--max-memory GIB]
                [--workers N]
                [--slab-depth N]
                input [output]

Convert nifti to nifti-zarr.

positional arguments:
  input                         Input nifti file.
  output                        Output zarr directory.
                                When not specified, write to input directory.

optional arguments:
  -h, --help                    Show this help message and exit.
  --chunk CHUNK                 Spatial chunk size.
  --unchunk-channels            Save all chanels in a single chunk.
                                Unchunk if you want to display all channels
                                as a single RGB layer in neuroglancer.
                                Chunked by default, unless datatype is RGB.
  --unchunk-time                Save all timepoints in a single chunk.
                                Unchunk if you want to display all timepoints
                                as a single RGB layer in neuroglancer.
                                Chunked by default.
  --shard SHARD                 Spatial shard size, or "level" for one
                                shard per pyramid level (streaming only).
  --unshard-channels            Save all channels in a single shard.
  --unshard-time                Save all timepoints in a single shard.
  --levels LEVELS               Number of levels in the pyramid.
                                If -1 (default), use as many levels as possible.
  --method {gaussian,laplacian,mean}
                                Pyramid method. Default: gaussian, or mean
                                with --streaming.
  --fill FILL                   Missing value.
  --compressor {blosc,zlib}     Compressor.
  --label                       Segmentation volume.
  --no-label                    Not a segmentation volume.
  --no-time                     No time dimension.
  --no-pyramid-axis {x,y,z}     Thick slice axis that should not be downsampled.
  --ome-version {auto,0.5,0.6}  OME-Zarr specification version.
                                Default "auto" (currently "0.6"). Writing 0.5
                                will be deprecated in a future release.
  --validate                    Validate the Zarr with the `ome-zarr-models` package.
  --streaming                   Single pass over z-slabs with bounded memory
                                (3D only; 2x mean pyramid).
  --max-memory GIB              Streaming memory budget in GiB.
  --workers N                   Streaming compression threads
                                (default: all CPUs).
  --slab-depth N                Streaming base-level slices per batch.
```

### Large volumes: streaming conversion

By default `nii2zarr` loads the whole volume and builds the pyramid in
memory (about 13x the volume size at peak). With `--streaming`, it reads
z-slabs from the NIfTI file and writes level 0 and a 2x windowed-mean
pyramid in a single pass, so memory is bounded by a few slabs whatever the
volume size. Sharded output is appended to shard files as chunks fill, so
`--shard level` (one shard per pyramid level) costs no extra memory.

```shell
nii2zarr --streaming --shard level --chunk 64 big.nii.gz big.nii.zarr
```

For example, a 900 x 1100 x 1800 int16 MRI volume converts with a peak of
1.7 GB (45 GB in memory), and a 1140 x 800 x 1320 uint16 volume with
0.9 GB (34 GB in memory), with 8 threads. Install `indexed_gzip` to read
`.nii.gz` slabs efficiently.

Output is always Zarr v3. With OME-Zarr 0.6, the NIfTI qform/sform spaces
are also described as the coordinate systems `nifti:qform` / `nifti:sform`,
each with an affine transform from the `intrinsic` (scaled voxel) system.

### NIfTI-Zarr to NIfTI

```text
usage: zarr2nii [-h] [--level LEVEL] input [output]

Convert nifti-zarr to nifti. Reads Zarr v2 and v3, and OME-Zarr 0.4-0.6.

positional arguments:
  input          Input zarr directory
  output         Output nifti file.
                 When not provided, write to the same directory as input

optional arguments:
  -h, --help     Show this help message and exit.
  --level LEVEL  Pyramid level to extract (default: 0 = finest).
```

## Citation

If your project utilizes the `nifti-zarr-py` package, please cite the following DOI:

<a href="https://doi.org/10.5281/zenodo.16575942">
  <img src="https://zenodo.org/badge/DOI/10.5281/zenodo.16575942.svg" alt="zenodo">
</a>
