# Welcome to NIfTI-Zarr

NIfTI-Zarr (`.nii.zarr`) is a format for storing neuroimaging data in
[Zarr](https://zarr.dev) for improved performance in the cloud. It stores a
NIfTI image as an
[OME-Zarr](https://ngff.openmicroscopy.org) multi-resolution image, and keeps
the original NIfTI header alongside it, so the data can be streamed, viewed
and processed at any scale without losing the NIfTI metadata that
neuroimaging tools rely on.

## Why NIfTI-Zarr

Classic neuroimaging files such as `.nii.gz` store the whole image as one
contiguous array in a single file. At large scales this means that they:

- store only one resolution, so there is no quick low-resolution overview;
- can't be read efficiently in parallel chunks;
- don't compress 3D image data efficiently.

Zarr and OME-Zarr solve these problems with
chunked, compressed, multi-resolution storage, but OME-Zarr can't yet express
the affine transforms and intensity scaling that NIfTI images carry.
NIfTI-Zarr adds that NIfTI layer on top of OME-Zarr, in the simplest way
possible.

## Design principles

- **OME-Zarr compliant:** every `.nii.zarr` file is a valid OME-Zarr image, so
  OME-Zarr viewers can display it.
- **OME-Zarr minimal:** it uses only the OME-Zarr metadata needed to describe
  multi-resolution neuroimaging data.
- **NIfTI compliant:** the binary NIfTI header is stored unchanged in a
  `nifti` Zarr array, with an optional JSON version for readability.
- **NIfTI priority:** where the NIfTI header and the OME-Zarr metadata
  disagree, the NIfTI header wins.

The full rules are in the [specification](specification/index.md), and the
schema for the JSON version of the header is on the
[NIfTI header in JSON form](specification/schema.md) page.

## Quick start

Install the Python package:

```bash
pip install nifti-zarr
```

Convert a NIfTI file to NIfTI-Zarr from the command line:

```bash
nii2zarr mri.nii.gz mri.nii.zarr
```

Or convert from Python, and load a NIfTI-Zarr back as a
[`nibabel`](https://nipy.org/nibabel/) image:

```python
from niizarr import nii2zarr, zarr2nii

nii2zarr("mri.nii.gz", "mri.nii.zarr")
img = zarr2nii("mri.nii.zarr")
```

See the [Python package](python-package/index.md) page for all options, and
the [Python API docs](python-package/api.md) for every function.

## Implementations

- **Python:** [nifti-zarr-py](python-package/index.md), documented on this
  site.
- **Neuroglancer:** [ngtools](https://neuroscales.github.io/ngtools/)
  displays NIfTI-Zarr files with the correct orientation in
  [neuroglancer](https://github.com/google/neuroglancer).
