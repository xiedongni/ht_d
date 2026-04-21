from __future__ import annotations


def test_hook_service_dispatches_python_callable_and_isolates_failures():
    from src.application.services.hook_service import HookService

    received = []

    def _ok_hook(event):
        received.append({"name": event["name"], "job_id": event["job_id"]})
        return {"accepted": True}

    def _failing_hook(event):
        del event
        raise RuntimeError("hook failure")

    service = HookService()
    result = service.dispatch_event(
        {
            "name": "job_submitted",
            "job_id": "job-hook-001",
            "timestamp": "2026-04-01T00:00:00Z",
            "payload": {"task": "train"},
        },
        hooks=[
            {"name": "ok", "executor": _ok_hook},
            {"name": "fail", "executor": _failing_hook},
        ],
    )

    assert received == [{"name": "job_submitted", "job_id": "job-hook-001"}]
    assert result["delivered"] == 1
    assert result["failed"] == 1
    assert result["results"][0]["hook"] == "ok"
    assert result["results"][1]["hook"] == "fail"
    assert result["results"][1]["error"]["type"] == "RuntimeError"


def test_hook_service_supports_component_executor_and_event_mutation():
    from src.application.services.hook_service import HookService

    service = HookService()
    result = service.dispatch_event(
        {
            "name": "evaluate_step",
            "job_id": "job-hook-002",
            "payload": {"reward": 1.0, "info": {}},
            "context": {
                "environment": {
                    "training_agent_key": "red_0",
                    "red_satellite": {"body_quaternion": [1.0, 0.0, 0.0, 0.0]},
                    "satellite_configs": {},
                }
            },
        },
        hooks=[
            {
                "name": "quat_to_axes",
                "executor": {
                    "module": "src.hooks.step_trace_hooks",
                    "name": "quaternion_body_axes_hook",
                },
            }
        ],
    )

    assert result["delivered"] == 1
    assert result["failed"] == 0
    attitude = result["event_after"]["payload"]["info"]["hook_data"]["attitude"]
    assert attitude["body_quaternion"] == [1.0, 0.0, 0.0, 0.0]
    assert attitude["body_axes_ref"]["x"] == [1.0, 0.0, 0.0]
