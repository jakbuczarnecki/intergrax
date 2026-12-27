# Filesystem (filesystem)

Category: `object_storage`

## Single public entrypoint

- **`FilesystemObjectStorageIntegration`** in `integration.py` is the only public provider class.
- Legacy catalog factories are compatibility shims delegating to `FilesystemObjectStorageIntegration`.
- Contract factory: `create_filesystem_object_storage_integration()`.

## Atomic create

- `put_if_absent` (`ConditionalObjectStorage`) has one winner among threads and processes; it never replaces an existing body or metadata and never exposes a partial body.
- Needs a file system with hard links (otherwise it raises) and leaves a `.put_if_absent.lock` file in the store root.
- Do not mix it with `put` on the same key concurrently: `put` overwrites and is not atomic.
