from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field
from starlette.exceptions import HTTPException as StarletteHTTPException

from src.file_browser import browse_path, list_nfs_mounts, mount_nfs_share, unmount_nfs_share


FILE_SERVER_ROOT = Path(os.environ.get("FILE_SERVER_ROOT", "/data/files")).expanduser().resolve()
FILE_SERVER_ROOT.mkdir(parents=True, exist_ok=True)

app = FastAPI(
    title="RayRL File Server",
    description="HTTP file gateway backed by a mounted filesystem or NFS share.",
    version="0.1.0",
)


class ListFilesRequest(BaseModel):
    path: str = Field(default=".", examples=[".", "jobs", "artifacts/train-001"])
    include_hidden: bool = Field(default=False, examples=[False])
    limit: int = Field(default=1000, ge=1, le=5000, examples=[1000])


class MountNfsRequest(BaseModel):
    server: str = Field(..., examples=["192.168.99.242"])
    export_path: str = Field(..., examples=["/HT"])
    mount_point: Optional[str] = Field(default=None, examples=["/data/files"])
    port: Optional[int] = Field(default=None, examples=[2050])
    fs_type: str = Field(default="nfs", examples=["nfs"])
    options: Optional[str | list[str]] = Field(default=None, examples=["rw,vers=4.1"])


class UnmountNfsRequest(BaseModel):
    mount_point: Optional[str] = Field(default=None, examples=["/data/files"])
    lazy: bool = Field(default=False, examples=[False])
    force: bool = Field(default=False, examples=[False])


class MakeDirectoryRequest(BaseModel):
    path: str = Field(..., examples=["jobs/run-001"])


class ReadTextRequest(BaseModel):
    path: str = Field(..., examples=["jobs/run-001/result.json"])
    encoding: str = Field(default="utf-8", examples=["utf-8"])


class WriteTextRequest(BaseModel):
    path: str = Field(..., examples=["jobs/run-001/result.json"])
    content: str = Field(default="", examples=['{"status":"ok"}'])
    encoding: str = Field(default="utf-8", examples=["utf-8"])


@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(request: Request, exc: StarletteHTTPException):
    if exc.status_code == 404:
        return JSONResponse(
            status_code=404,
            content={
                "detail": {
                    "type": "route_not_found",
                    "message": f"route not found: {request.method} {request.url.path}",
                    "hint": "Confirm the URL path is correct and restart the file server if new endpoints were just added.",
                }
            },
        )
    return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})


def _raise_bad_request(exc: Exception) -> None:
    raise HTTPException(status_code=400, detail={"type": "validation_error", "message": str(exc)}) from exc


def _raise_path_not_found(path: str) -> None:
    raise HTTPException(status_code=404, detail={"type": "path_not_found", "message": f"path not found: {path}"})


def _normalize_relative_path(raw_path: Any) -> str:
    text = str(raw_path or "").strip()
    if not text:
        return "."
    return text.lstrip("/")


def _resolve_under_root(raw_path: Any) -> Path:
    relative = _normalize_relative_path(raw_path)
    candidate = (FILE_SERVER_ROOT / relative).resolve()
    try:
        candidate.relative_to(FILE_SERVER_ROOT)
    except ValueError as exc:
        raise ValueError(f"path escapes file server root: {raw_path}") from exc
    return candidate


def _response_ok(data: Dict[str, Any], message: str = "ok") -> Dict[str, Any]:
    return {"success": True, "message": message, "data": data, "error": None}


@app.get("/health")
def health() -> Dict[str, Any]:
    return _response_ok(
        {
            "service": "rayrl-file-server",
            "status": "up",
            "rootDir": FILE_SERVER_ROOT.as_posix(),
        }
    )


@app.get("/files/root")
def files_root() -> Dict[str, Any]:
    return _response_ok({"rootDir": FILE_SERVER_ROOT.as_posix()})


@app.get("/files/nfs-mounts")
def get_nfs_mounts() -> Dict[str, Any]:
    try:
        data = list_nfs_mounts()
    except Exception as exc:
        raise HTTPException(status_code=500, detail={"type": "nfs_mount_list_error", "message": str(exc)}) from exc
    return _response_ok(data)


@app.post("/files/mount-nfs")
def mount_nfs(payload: MountNfsRequest) -> Dict[str, Any]:
    body = payload.model_dump(exclude_none=True)
    try:
        mount_point = body.get("mount_point") or FILE_SERVER_ROOT.as_posix()
        data = mount_nfs_share(
            server=body.get("server"),
            export_path=body.get("export_path"),
            mount_point=mount_point,
            port=body.get("port"),
            fs_type=body.get("fs_type", "nfs"),
            options=body.get("options"),
        )
    except ValueError as exc:
        _raise_bad_request(exc)
    except Exception as exc:
        if isinstance(exc, HTTPException):
            raise
        detail = {
            "type": "nfs_mount_error",
            "message": str(exc),
        }
        if hasattr(exc, "cmd"):
            detail["command"] = getattr(exc, "cmd", None)
            detail["returncode"] = getattr(exc, "returncode", None)
            detail["stdout"] = getattr(exc, "stdout", "")
            detail["stderr"] = getattr(exc, "stderr", "")
            detail["hint"] = (
                "Check mount permissions on this container, confirm the export path exists, "
                "and verify the NFS server/port are reachable."
            )
        raise HTTPException(status_code=500, detail=detail) from exc
    return _response_ok(data, message="nfs mounted")


@app.post("/files/unmount-nfs")
def unmount_nfs(payload: UnmountNfsRequest) -> Dict[str, Any]:
    body = payload.model_dump(exclude_none=True)
    try:
        mount_point = body.get("mount_point") or FILE_SERVER_ROOT.as_posix()
        data = unmount_nfs_share(
            mount_point=mount_point,
            lazy=body.get("lazy", False),
            force=body.get("force", False),
        )
    except ValueError as exc:
        _raise_bad_request(exc)
    except Exception as exc:
        detail = {
            "type": "nfs_unmount_error",
            "message": str(exc),
        }
        if hasattr(exc, "cmd"):
            detail["command"] = getattr(exc, "cmd", None)
            detail["returncode"] = getattr(exc, "returncode", None)
            detail["stdout"] = getattr(exc, "stdout", "")
            detail["stderr"] = getattr(exc, "stderr", "")
            detail["hint"] = "Check whether the mount point is mounted and whether this container has permission to unmount it."
        raise HTTPException(status_code=500, detail=detail) from exc
    return _response_ok(data, message="nfs unmounted")


@app.post("/files/list")
def list_files(payload: ListFilesRequest) -> Dict[str, Any]:
    body = payload.model_dump()
    try:
        target = _resolve_under_root(body.get("path"))
        include_hidden = bool(body.get("include_hidden", False))
        limit = int(body.get("limit", 1000))
        data = browse_path(target.as_posix(), include_hidden=include_hidden, limit=limit)
        data["rootDir"] = FILE_SERVER_ROOT.as_posix()
        data["relativePath"] = target.relative_to(FILE_SERVER_ROOT).as_posix() if target != FILE_SERVER_ROOT else "."
    except FileNotFoundError as exc:
        _raise_path_not_found(str(exc).split(": ", 1)[-1])
    except ValueError as exc:
        _raise_bad_request(exc)
    except Exception as exc:
        raise HTTPException(status_code=500, detail={"type": "file_list_error", "message": str(exc)}) from exc
    return _response_ok(data)


@app.post("/files/mkdir")
def make_directory(payload: MakeDirectoryRequest) -> Dict[str, Any]:
    try:
        target = _resolve_under_root(payload.path)
        target.mkdir(parents=True, exist_ok=True)
    except ValueError as exc:
        _raise_bad_request(exc)
    except Exception as exc:
        raise HTTPException(status_code=500, detail={"type": "mkdir_error", "message": str(exc)}) from exc
    return _response_ok({"path": target.as_posix(), "created": True}, message="directory created")


@app.post("/files/read-text")
def read_text(payload: ReadTextRequest) -> Dict[str, Any]:
    try:
        target = _resolve_under_root(payload.path)
        if not target.exists():
            _raise_path_not_found(target.as_posix())
        content = target.read_text(encoding=str(payload.encoding))
    except HTTPException:
        raise
    except ValueError as exc:
        _raise_bad_request(exc)
    except Exception as exc:
        raise HTTPException(status_code=500, detail={"type": "read_text_error", "message": str(exc)}) from exc
    return _response_ok({"path": target.as_posix(), "content": content})


@app.post("/files/write-text")
def write_text(payload: WriteTextRequest) -> Dict[str, Any]:
    try:
        target = _resolve_under_root(payload.path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(str(payload.content), encoding=str(payload.encoding))
    except ValueError as exc:
        _raise_bad_request(exc)
    except Exception as exc:
        raise HTTPException(status_code=500, detail={"type": "write_text_error", "message": str(exc)}) from exc
    return _response_ok({"path": target.as_posix(), "written": True}, message="text written")


@app.post("/files/upload")
async def upload_file(
    path: str = Form(...),
    file: UploadFile = File(...),
) -> Dict[str, Any]:
    size_bytes = 0
    try:
        target = _resolve_under_root(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("wb") as output:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                output.write(chunk)
                size_bytes += len(chunk)
    except ValueError as exc:
        _raise_bad_request(exc)
    except Exception as exc:
        raise HTTPException(status_code=500, detail={"type": "upload_error", "message": str(exc)}) from exc
    finally:
        await file.close()
    return _response_ok(
        {
            "path": target.as_posix(),
            "filename": file.filename,
            "sizeBytes": size_bytes,
        },
        message="file uploaded",
    )


@app.get("/files/download")
def download_file(path: str) -> FileResponse:
    try:
        target = _resolve_under_root(path)
        if not target.exists():
            _raise_path_not_found(target.as_posix())
        if not target.is_file():
            raise ValueError("download target must be a file")
    except HTTPException:
        raise
    except ValueError as exc:
        _raise_bad_request(exc)
    return FileResponse(target.as_posix(), filename=target.name)


@app.delete("/files/delete")
def delete_path(path: str) -> Dict[str, Any]:
    try:
        target = _resolve_under_root(path)
        if not target.exists():
            _raise_path_not_found(target.as_posix())
        if target.is_dir():
            target.rmdir()
        else:
            target.unlink()
    except HTTPException:
        raise
    except OSError as exc:
        raise HTTPException(
            status_code=409,
            detail={"type": "delete_error", "message": str(exc), "hint": "Directory delete only supports empty directories."},
        ) from exc
    except ValueError as exc:
        _raise_bad_request(exc)
    return _response_ok({"path": target.as_posix(), "deleted": True}, message="path deleted")
