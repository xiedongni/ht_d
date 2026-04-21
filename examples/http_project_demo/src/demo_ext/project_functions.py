from __future__ import annotations

from typing import Any, Dict, List


def build_demo_payload(*, project: str, score: float, tags: List[str] | None = None) -> Dict[str, Any]:
    normalized_tags = [str(item) for item in (tags or [])]
    return {
        "project": str(project),
        "score": float(score),
        "tags": normalized_tags,
        "tag_count": len(normalized_tags),
        "summary": f"{project}:{float(score):.2f}",
    }
