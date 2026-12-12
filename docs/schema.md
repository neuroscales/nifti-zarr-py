# NIfTI header in JSON form

The JSON variant of the NIfTI header, stored in the attributes of the
`nifti` Zarr array (`nifti/zarr.json`) (see [section 2.4 of the specification](specification.md#24-nifti-header)),
is described by the JSON schema below. Its canonical location is
<https://github.com/neuroscales/nifti-zarr/blob/main/nifti-zarr-schema.json>.

## Schema

```json title="nifti-zarr-schema.json"
--8<-- "nifti-zarr-schema/nifti-zarr-schema.json"
```
