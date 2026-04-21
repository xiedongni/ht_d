import json
import logging
from datetime import datetime, timezone
from typing import Any, Dict, Optional


class RedisStreamPublisher:
    """轻量 Redis Stream 发布器（用于评估事件推送）。"""

    def __init__(self, redis_url: str, stream_key: str, maxlen: int = 100000) -> None:
        self.redis_url = redis_url
        self.stream_key = stream_key
        self.maxlen = int(maxlen)
        self._client = None
        self._enabled = True
        self._logger = logging.getLogger("RedisStreamPublisher")

    def _ensure_client(self) -> bool:
        if self._client is not None:
            return True

        try:
            import redis

            self._client = redis.Redis.from_url(self.redis_url, decode_responses=True)
            self._client.ping()
            return True
        except Exception as exc:
            self._enabled = False
            self._logger.warning("redis publisher disabled: %s", exc)
            return False

    def publish(self, event: Dict[str, Any]) -> Optional[str]:
        if not self._enabled:
            return None
        if not self._ensure_client():
            return None

        payload = {
            "event": json.dumps(event, ensure_ascii=False),
        }

        try:
            return self._client.xadd(self.stream_key, payload, maxlen=self.maxlen, approximate=True)
        except Exception as exc:
            self._logger.warning("redis xadd failed: %s", exc)
            return None


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def build_event(
    event_type: str,
    job_id: str,
    task: str,
    seq: int,
    payload: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    return {
        "eventType": event_type,
        "jobId": job_id,
        "task": task,
        "seq": int(seq),
        "ts": _utc_now_iso(),
        "payload": payload or {},
    }


def build_job_status_event(
    *,
    job_id: str,
    task: str,
    status: str,
    message: str,
    seq: int,
    reason: Optional[str] = None,
    snapshot: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "schemaVersion": 1,
        "jobId": job_id,
        "task": task,
        "status": status,
        "message": message,
    }
    if reason:
        payload["reason"] = reason
    if isinstance(snapshot, dict):
        payload["snapshot"] = snapshot
    return build_event(
        event_type="job_status",
        job_id=job_id,
        task=task,
        seq=seq,
        payload=payload,
    )


def create_redis_publisher_from_config(config_dict: Dict[str, Any]) -> Optional[RedisStreamPublisher]:
    redis_cfg = config_dict.get("redis", {}) if isinstance(config_dict, dict) else {}
    if not bool(redis_cfg.get("enabled", False)):
        return None

    redis_url = str(redis_cfg.get("url", "redis://127.0.0.1:6379/0"))
    stream_key = str(redis_cfg.get("stream_key", "rayrl:evaluate:events"))
    maxlen = int(redis_cfg.get("maxlen", 100000))
    return RedisStreamPublisher(redis_url=redis_url, stream_key=stream_key, maxlen=maxlen)
