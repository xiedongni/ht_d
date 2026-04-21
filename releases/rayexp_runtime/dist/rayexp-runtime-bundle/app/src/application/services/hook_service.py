from __future__ import annotations

import copy
from typing import Any, Dict, Iterable, List

from src.config_runtime import call_component, deep_merge_dicts


class HookService:
    def dispatch_event(self, event: Dict[str, Any], *, hooks: Iterable[Dict[str, Any]] | None = None) -> Dict[str, Any]:
        event_copy = copy.deepcopy(event)
        current_event = copy.deepcopy(event)
        results: List[Dict[str, Any]] = []
        delivered = 0
        failed = 0

        for hook in hooks or []:
            hook_name = str(hook.get("name") or "hook")
            executor = hook.get("executor")
            if callable(executor):
                executor_fn = executor
            elif isinstance(executor, dict):
                executor_cfg = copy.deepcopy(executor)
                executor_fn = lambda payload, cfg=executor_cfg, hook_spec=copy.deepcopy(hook): call_component(
                    cfg,
                    event=payload,
                    hook=hook_spec,
                )
            else:
                failed += 1
                results.append(
                    {
                        "hook": hook_name,
                        "ok": False,
                        "error": {"type": "TypeError", "message": "hook executor is not callable"},
                    }
                )
                continue
            try:
                outcome = executor_fn(copy.deepcopy(current_event))
            except Exception as exc:
                failed += 1
                results.append(
                    {
                        "hook": hook_name,
                        "ok": False,
                        "error": {"type": type(exc).__name__, "message": str(exc)},
                    }
                )
            else:
                delivered += 1
                if isinstance(outcome, dict):
                    if isinstance(outcome.get("event"), dict):
                        current_event = copy.deepcopy(outcome["event"])
                    elif isinstance(outcome.get("merge"), dict):
                        current_event = deep_merge_dicts(current_event, outcome["merge"])
                results.append({"hook": hook_name, "ok": True, "result": outcome})

        return {
            "event": event_copy,
            "event_after": current_event,
            "delivered": delivered,
            "failed": failed,
            "results": results,
        }
