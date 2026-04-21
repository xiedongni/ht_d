from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Protocol


class JobStatus(str, Enum):
    SUBMITTED = "submitted"
    RUNNING = "running"
    PAUSING = "pausing"
    PAUSED = "paused"
    CANCELING = "canceling"
    CANCELED = "canceled"
    SUCCEEDED = "succeeded"
    FAILED = "failed"


class TaskType(str, Enum):
    TRAIN = "train"
    EVALUATE = "evaluate"
    RUN = "run"
    TRAIN_AND_EVALUATE = "train_and_evaluate"


FINAL_JOB_STATUSES = {
    JobStatus.CANCELED,
    JobStatus.SUCCEEDED,
    JobStatus.FAILED,
}


@dataclass
class JobSnapshot:
    job_id: str
    task: str
    status: str
    message: str
    created_at: str
    updated_at: str
    started_at: Optional[str] = None
    finished_at: Optional[str] = None
    result: Optional[Dict[str, Any]] = None
    error: Optional[Dict[str, Any]] = None
    checkpoint_path: Optional[str] = None
    latest_metrics: Optional[Dict[str, Any]] = None
    completed_iterations: Optional[int] = None
    total_iterations: Optional[int] = None
    progress_percent: Optional[float] = None
    cancel_requested: bool = False
    pause_requested: bool = False
    supports_resume: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        completed_iterations = _normalize_optional_int(self.completed_iterations)
        total_iterations = _normalize_optional_int(self.total_iterations)
        progress_percent = _normalize_optional_progress(
            self.progress_percent,
            status=self.status,
            completed_iterations=completed_iterations,
            total_iterations=total_iterations,
        )
        data["completed_iterations"] = completed_iterations
        data["total_iterations"] = total_iterations
        data["progress_percent"] = progress_percent
        data["jobId"] = self.job_id
        data["createdAt"] = self.created_at
        data["updatedAt"] = self.updated_at
        data["startedAt"] = self.started_at
        data["finishedAt"] = self.finished_at
        data["checkpointPath"] = self.checkpoint_path
        data["latestMetrics"] = self.latest_metrics
        data["completedIterations"] = completed_iterations
        data["totalIterations"] = total_iterations
        data["progressPercent"] = progress_percent
        data["cancelRequested"] = self.cancel_requested
        data["pauseRequested"] = self.pause_requested
        data["supportsResume"] = self.supports_resume
        return data


def job_snapshot_from_dict(data: Dict[str, Any]) -> JobSnapshot:
    return JobSnapshot(
        job_id=data["job_id"],
        task=data["task"],
        status=data["status"],
        message=data["message"],
        created_at=data["created_at"],
        updated_at=data["updated_at"],
        started_at=data.get("started_at"),
        finished_at=data.get("finished_at"),
        result=data.get("result"),
        error=data.get("error"),
        checkpoint_path=data.get("checkpoint_path"),
        latest_metrics=data.get("latest_metrics"),
        completed_iterations=_normalize_optional_int(data.get("completed_iterations", data.get("completedIterations"))),
        total_iterations=_normalize_optional_int(data.get("total_iterations", data.get("totalIterations"))),
        progress_percent=_normalize_optional_progress(
            data.get("progress_percent", data.get("progressPercent")),
            status=data.get("status"),
            completed_iterations=_normalize_optional_int(data.get("completed_iterations", data.get("completedIterations"))),
            total_iterations=_normalize_optional_int(data.get("total_iterations", data.get("totalIterations"))),
        ),
        cancel_requested=bool(data.get("cancel_requested", False)),
        pause_requested=bool(data.get("pause_requested", False)),
        supports_resume=bool(data.get("supports_resume", False)),
        metadata=data.get("metadata", {}),
    )


def _normalize_optional_int(value: Any) -> Optional[int]:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _normalize_optional_progress(
    value: Any,
    *,
    status: Any,
    completed_iterations: Optional[int],
    total_iterations: Optional[int],
) -> Optional[float]:
    if value is not None and value != "":
        try:
            return _clamp_progress(float(value))
        except (TypeError, ValueError):
            pass
    return _derive_progress_percent(
        status=status,
        completed_iterations=completed_iterations,
        total_iterations=total_iterations,
    )


def _derive_progress_percent(
    *,
    status: Any,
    completed_iterations: Optional[int],
    total_iterations: Optional[int],
) -> Optional[float]:
    normalized_status = str(status or "").strip().lower()
    completed = max(0, int(completed_iterations or 0))
    total = _normalize_optional_int(total_iterations)
    if total is not None and total > 0:
        if normalized_status == JobStatus.SUCCEEDED.value:
            completed = max(completed, total)
        return _clamp_progress((completed / total) * 100.0)
    if normalized_status == JobStatus.SUCCEEDED.value:
        return 100.0
    if normalized_status in {
        JobStatus.SUBMITTED.value,
        JobStatus.RUNNING.value,
        JobStatus.PAUSING.value,
        JobStatus.PAUSED.value,
        JobStatus.CANCELING.value,
        JobStatus.CANCELED.value,
        JobStatus.FAILED.value,
    }:
        return 0.0
    return None


def _clamp_progress(value: float) -> float:
    return round(max(0.0, min(100.0, float(value))), 2)


class JobServiceProtocol(Protocol):
    def submit_job(self, config: Dict[str, Any]) -> Dict[str, Any]:
        ...

    def get_job(self, job_id: str) -> JobSnapshot:
        ...

    def list_jobs(
        self,
        status: Optional[str] = None,
        *,
        statuses: Optional[List[str]] = None,
        task: Optional[str] = None,
        tasks: Optional[List[str]] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> List[JobSnapshot]:
        ...

    def list_job_ids(
        self,
        status: Optional[str] = None,
        *,
        statuses: Optional[List[str]] = None,
        task: Optional[str] = None,
        tasks: Optional[List[str]] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> Dict[str, Any]:
        ...

    def summarize_jobs(
        self,
        status: Optional[str] = None,
        *,
        statuses: Optional[List[str]] = None,
        task: Optional[str] = None,
        tasks: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        ...

    def get_jobs(self, job_ids: List[str]) -> Dict[str, Any]:
        ...

    def cancel_job(self, job_id: str) -> JobSnapshot:
        ...

    def interrupt_job(self, job_id: str) -> JobSnapshot:
        ...

    def resume_job(self, job_id: str) -> JobSnapshot:
        ...

    def delete_job(self, job_id: str) -> Dict[str, Any]:
        ...

    def get_logs(self, job_id: str, tail: int = 200) -> Dict[str, Any]:
        ...

    def get_latest_frame(self, job_id: str) -> Dict[str, Any]:
        ...

    def get_frames(self, job_id: str, limit: int = 100) -> Dict[str, Any]:
        ...
