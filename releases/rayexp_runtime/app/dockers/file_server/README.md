# File Server Container

This folder contains a standalone HTTP file gateway container for RayRL.

## What It Does

- auto-starts a FastAPI file service when the container starts
- can auto-mount an NFS export after the HTTP service becomes healthy
- exposes file APIs for list, mkdir, read, write, upload, download, delete
- keeps the training container decoupled from NFS mount privileges

## Deploy On The Host

```bash
cd /path/to/HT-EXP
bash dockers/file_server/deploy_file_server.sh
```

After startup:

- Swagger UI: `http://127.0.0.1:8088/docs`
- Health: `http://127.0.0.1:8088/health`
- Root info: `http://127.0.0.1:8088/files/root`

## Default Deployment Values

- `NFS_SERVER=192.168.99.242`
- `NFS_EXPORT_PATH=/HT`
- `NFS_PORT=` (empty means use the server's default NFS port, usually `2049`)
- `BASE_IMAGE=python:3.11-slim`
- `HOST_PORT=8088`
- `CONTAINER_PORT=8080`
- `FILE_SERVER_ROOT=/data/files`
- `NFS_MOUNT_POINT=/data/files`
- `AUTO_MOUNT_NFS=true`
- `CONTAINER_AUTO_MOUNT_NFS=false`

`mount_point` does not need to exist in advance. The container creates it automatically before mounting.

## Common Overrides

Disable automatic NFS mount:

```bash
AUTO_MOUNT_NFS=false bash dockers/file_server/deploy_file_server.sh
```

Force direct container-start mount instead of post-start HTTP mount:

```bash
AUTO_MOUNT_NFS=true \
CONTAINER_AUTO_MOUNT_NFS=true \
bash dockers/file_server/deploy_file_server.sh
```

Use privileged mode if the host security policy blocks `mount`:

```bash
PRIVILEGED_MODE=true bash dockers/file_server/deploy_file_server.sh
```

Use a host bind mount instead of NFS:

```bash
AUTO_MOUNT_NFS=false \
DOCKER_EXTRA_ARGS="-v /srv/rayrl-files:/data/files" \
bash dockers/file_server/deploy_file_server.sh
```

Use a preloaded local image when the host cannot pull from Docker Hub:

```bash
BASE_IMAGE=space-sim-ray:v1 bash dockers/file_server/deploy_file_server.sh
```

Example that matches the currently verified server export:

```bash
BASE_IMAGE=space-sim-ray:v1 \
AUTO_MOUNT_NFS=true \
NFS_SERVER=192.168.99.242 \
NFS_EXPORT_PATH=/data \
NFS_OPTIONS=rw,nolock \
bash dockers/file_server/deploy_file_server.sh
```

## Main Endpoints

- `GET /health`
- `GET /files/root`
- `GET /files/nfs-mounts`
- `POST /files/mount-nfs`
- `POST /files/unmount-nfs`
- `POST /files/list`
- `POST /files/mkdir`
- `POST /files/read-text`
- `POST /files/write-text`
- `POST /files/upload`
- `GET /files/download?path=...`
- `DELETE /files/delete?path=...`

All successful responses now use the same envelope:

```json
{
  "success": true,
  "message": "ok",
  "data": {},
  "error": null
}
```

Route-not-found errors now return a structured payload:

```json
{
  "detail": {
    "type": "route_not_found",
    "message": "route not found: POST /files/mount",
    "hint": "Confirm the URL path is correct and restart the file server if new endpoints were just added."
  }
}
```

`export_path` means the path exported by the NFS server itself, which is the value you see from commands like `showmount -e 192.168.99.242`, for example `/HT` or `/data`.

## Example Requests

Health:

```bash
curl http://127.0.0.1:8088/health
```

List root:

```bash
curl -X POST http://127.0.0.1:8088/files/list \
  -H 'Content-Type: application/json' \
  -d '{"path":".","include_hidden":false,"limit":1000}'
```

Example response:

```json
{
  "success": true,
  "message": "ok",
  "data": {
    "originalPath": "/data/files",
    "resolvedPath": "/data/files",
    "pathKind": "local_path",
    "exists": true,
    "isDirectory": true,
    "items": [],
    "count": 0,
    "truncated": false,
    "rootDir": "/data/files",
    "relativePath": "."
  },
  "error": null
}
```

Create a directory:

```bash
curl -X POST http://127.0.0.1:8088/files/mkdir \
  -H 'Content-Type: application/json' \
  -d '{"path":"jobs/demo-run"}'
```

Write text:

```bash
curl -X POST http://127.0.0.1:8088/files/write-text \
  -H 'Content-Type: application/json' \
  -d '{"path":"jobs/demo-run/result.json","content":"{\"status\":\"ok\"}","encoding":"utf-8"}'
```

Read text:

```bash
curl -X POST http://127.0.0.1:8088/files/read-text \
  -H 'Content-Type: application/json' \
  -d '{"path":"jobs/demo-run/result.json","encoding":"utf-8"}'
```

Upload a file:

```bash
curl -X POST http://127.0.0.1:8088/files/upload \
  -F 'path=jobs/demo-run/model.zip' \
  -F 'file=@./model.zip'
```

Download a file:

```bash
curl -L 'http://127.0.0.1:8088/files/download?path=jobs/demo-run/model.zip' -o ./model.zip
```

Manual NFS mount request:

```bash
curl -X POST http://127.0.0.1:8088/files/mount-nfs \
  -H 'Content-Type: application/json' \
  -d '{"server":"192.168.99.242","export_path":"/data","mount_point":"/data/files","fs_type":"nfs","options":"rw,nolock"}'
```

Example success response:

```json
{
  "success": true,
  "message": "nfs mounted",
  "data": {
    "mounted": true,
    "server": "192.168.99.242",
    "exportPath": "/data",
    "mountPoint": "/data/files",
    "fsType": "nfs"
  },
  "error": null
}
```

Example failure response:

```json
{
  "detail": {
    "type": "nfs_mount_error",
    "message": "mount command failed ...",
    "command": ["mount", "-t", "nfs", "-o", "rw,nolock", "192.168.99.242:/data", "/data/files"],
    "returncode": 32,
    "stdout": "",
    "stderr": "mount.nfs: access denied by server",
    "hint": "Check mount permissions on this container, confirm the export path exists, and verify the NFS server/port are reachable."
  }
}
```

Manual NFS unmount request:

```bash
curl -X POST http://127.0.0.1:8088/files/unmount-nfs \
  -H 'Content-Type: application/json' \
  -d '{"mount_point":"/data/files","lazy":false,"force":false}'
```

Query current mounted NFS list:

```bash
curl http://127.0.0.1:8088/files/nfs-mounts
```

Read back the current file-server root:

```bash
curl http://127.0.0.1:8088/files/root
```

## Notes

- The NFS mount exists inside the file-server container namespace, not inside your training container.
- Your training and evaluation services should access artifacts over HTTP, not by assuming the NFS mount is visible locally.
- `POST /files/list`, `POST /files/read-text`, and `POST /files/write-text` require a JSON object body. Sending a raw JSON string instead of an object will fail validation.
- If deployment fails, run `docker logs -f rayrl-file-server` and inspect the detailed mount error payload returned by `/files/mount-nfs`.
