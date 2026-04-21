from __future__ import annotations

import argparse
import traceback


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Background runner for persisted rayexp plans")
    parser.add_argument("--project-dir", required=True)
    parser.add_argument("--plan-run-id", required=True)
    args = parser.parse_args(argv)

    from src.application.services.execution_service import ExecutionService

    service = ExecutionService()
    try:
        snapshot = service.run_submitted_plan(args.project_dir, args.plan_run_id)
        return 0 if str(snapshot.get("status") or "") == "succeeded" else 1
    except Exception:
        traceback.print_exc()
        try:
            service.mark_plan_run_failed(args.project_dir, args.plan_run_id, traceback.format_exc())
        except Exception:
            traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
