# Building the docs

The site is built with [Zensical](https://zensical.org) from `mkdocs.yml`.

## Preview locally

From the root of the repository, check out the specification submodule,
install the dependencies (requires pip >= 25.1) and start a live preview at
<http://localhost:8000>:

```bash
git submodule update --init
pip install --group docs
zensical serve
```

Run `zensical build --strict` instead to build the site into `site/`.

## Where the content comes from

These pages are included from other files, so edit the source rather than
the file in `docs/`:

| Page | Source |
| ---- | ------ |
| Specification overview | `nifti-zarr-schema/README.md` |
| NIfTI header in JSON form | `nifti-zarr-schema/nifti-zarr-schema.json` |
| Python package | `README.md` |
| Python API docs | Docstrings in the `niizarr` package |

`nifti-zarr-schema` is a submodule pointing to the
[neuroscales/nifti-zarr](https://github.com/neuroscales/nifti-zarr)
repository.

## Publishing

The `Docs` workflow (`.github/workflows/docs.yml`) builds the site and
checks its internal links on every pull request. On pushes to `main` of
[neuroscales/nifti-zarr-py](https://github.com/neuroscales/nifti-zarr-py),
it also publishes the site to
<https://nifti-zarr.lincbrain.org>.
