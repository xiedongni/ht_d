from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Sequence


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TEST_ROOT = REPO_ROOT / "tests"
DEFAULT_LOG_ROOT = REPO_ROOT / "artifacts" / "test_runs"


@dataclass
class TestFileResult:
    path: str
    command: list[str]
    returncode: int
    duration_seconds: float
    status: str
    log_path: str
    junit_xml_path: str


TestFileResult.__test__ = False


def discover_test_files(root: Path, *, include_manual: bool = False) -> list[Path]:
    resolved_root = root.resolve()
    patterns = ["test_*.py"]
    if include_manual:
        patterns.append("manual_test_*.py")
    candidates = sorted(
        {
            path.resolve()
            for pattern in patterns
            for path in resolved_root.rglob(pattern)
        }
    )
    if include_manual:
        return candidates
    return [path for path in candidates if "manual" not in path.parts]


def slugify_test_path(path: Path, *, root: Path) -> str:
    relative = path.resolve().relative_to(root.resolve())
    return "__".join(relative.with_suffix("").parts)


def resolve_requested_files(root: Path, requested_files: Sequence[str] | None) -> list[Path]:
    if not requested_files:
        return []
    resolved: list[Path] = []
    seen: set[Path] = set()
    for item in requested_files:
        candidate = Path(item)
        if not candidate.is_absolute():
            root_relative = (root / candidate).expanduser().resolve()
            repo_relative = (REPO_ROOT / candidate).expanduser().resolve()
            if root_relative.is_file():
                candidate = root_relative
            else:
                candidate = repo_relative
        normalized = candidate.expanduser().resolve()
        if not normalized.is_file():
            raise FileNotFoundError(f"requested test file does not exist: {item}")
        if normalized in seen:
            continue
        seen.add(normalized)
        resolved.append(normalized)
    return resolved


def _classify_returncode(returncode: int) -> str:
    if returncode == 0:
        return "passed"
    if returncode == 5:
        return "no_tests"
    if returncode == 2:
        return "interrupted"
    return "failed"


def build_pytest_command(
    test_file: Path,
    *,
    basetemp: Path,
    junit_xml_path: Path,
    python_executable: str | Path | None = None,
    marker_expression: str | None = None,
    keyword_expression: str | None = None,
    extra_pytest_args: Sequence[str] | None = None,
) -> list[str]:
    command = [str(python_executable or sys.executable), "-m", "pytest", "-q", str(test_file)]
    if marker_expression:
        command.extend(["-m", marker_expression])
    if keyword_expression:
        command.extend(["-k", keyword_expression])
    command.extend(
        [
            "--basetemp",
            str(basetemp),
            f"--junitxml={junit_xml_path}",
        ]
    )
    if extra_pytest_args:
        command.extend(extra_pytest_args)
    return command


def run_test_file(
    test_file: Path,
    *,
    root: Path,
    run_dir: Path,
    python_executable: str | Path | None = None,
    marker_expression: str | None = None,
    keyword_expression: str | None = None,
    extra_pytest_args: Sequence[str] | None = None,
    env: dict[str, str] | None = None,
) -> TestFileResult:
    slug = slugify_test_path(test_file, root=root)
    log_path = run_dir / "logs" / f"{slug}.log"
    junit_xml_path = run_dir / "junit" / f"{slug}.xml"
    basetemp = run_dir / "basetemp" / slug
    log_path.parent.mkdir(parents=True, exist_ok=True)
    junit_xml_path.parent.mkdir(parents=True, exist_ok=True)
    basetemp.parent.mkdir(parents=True, exist_ok=True)
    command = build_pytest_command(
        test_file,
        basetemp=basetemp,
        junit_xml_path=junit_xml_path,
        python_executable=python_executable,
        marker_expression=marker_expression,
        keyword_expression=keyword_expression,
        extra_pytest_args=extra_pytest_args,
    )

    effective_env = os.environ.copy()
    if env:
        effective_env.update(env)
    effective_env.setdefault("PYTHONPATH", str(REPO_ROOT))

    started = time.monotonic()
    completed = subprocess.run(
        command,
        cwd=REPO_ROOT,
        env=effective_env,
        capture_output=True,
        text=True,
    )
    duration = time.monotonic() - started

    with log_path.open("w", encoding="utf-8") as handle:
        handle.write(f"# command\n{' '.join(shlex.quote(part) for part in command)}\n\n")
        handle.write(f"# returncode\n{completed.returncode}\n\n")
        handle.write(f"# duration_seconds\n{duration:.3f}\n\n")
        handle.write("# stdout\n")
        handle.write(completed.stdout)
        if completed.stdout and not completed.stdout.endswith("\n"):
            handle.write("\n")
        handle.write("\n# stderr\n")
        handle.write(completed.stderr)
        if completed.stderr and not completed.stderr.endswith("\n"):
            handle.write("\n")

    return TestFileResult(
        path=str(test_file.resolve().relative_to(root.resolve())),
        command=command,
        returncode=completed.returncode,
        duration_seconds=round(duration, 3),
        status=_classify_returncode(completed.returncode),
        log_path=str(log_path.resolve()),
        junit_xml_path=str(junit_xml_path.resolve()),
    )


def run_suite(
    test_files: Sequence[Path],
    *,
    root: Path,
    run_dir: Path,
    python_executable: str | Path | None = None,
    marker_expression: str | None = None,
    keyword_expression: str | None = None,
    extra_pytest_args: Sequence[str] | None = None,
    env: dict[str, str] | None = None,
    executor: Callable[..., TestFileResult] | None = None,
) -> list[TestFileResult]:
    results: list[TestFileResult] = []
    file_executor = executor or run_test_file
    for index, test_file in enumerate(test_files, start=1):
        print(f"[{index}/{len(test_files)}] {test_file.relative_to(root)}", flush=True)
        result = file_executor(
            test_file,
            root=root,
            run_dir=run_dir,
            python_executable=python_executable,
            marker_expression=marker_expression,
            keyword_expression=keyword_expression,
            extra_pytest_args=extra_pytest_args,
            env=env,
        )
        print(
            f"  -> {result.status} ({result.duration_seconds:.3f}s) log={Path(result.log_path).name}",
            flush=True,
        )
        results.append(result)
    return results


def write_summary(
    results: Sequence[TestFileResult],
    *,
    root: Path,
    run_dir: Path,
    args: argparse.Namespace,
    extra_pytest_args: Sequence[str] | None = None,
) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    for result in results:
        counts[result.status] = counts.get(result.status, 0) + 1
    payload = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "repo_root": str(REPO_ROOT),
        "test_root": str(root.resolve()),
        "run_dir": str(run_dir.resolve()),
        "arguments": {
            "include_manual": bool(args.include_manual),
            "marker_expression": args.marker_expression,
            "keyword_expression": args.keyword_expression,
            "python_executable": args.python_executable,
            "extra_pytest_args": list(extra_pytest_args or []),
        },
        "counts": counts,
        "results": [asdict(item) for item in results],
    }
    summary_path = run_dir / "summary.json"
    summary_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary_path


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the pytest suite file-by-file with isolated subprocesses.")
    parser.add_argument("--root", default=str(DEFAULT_TEST_ROOT), help="test root directory; defaults to ./tests")
    parser.add_argument(
        "--log-root",
        default=str(DEFAULT_LOG_ROOT),
        help="directory that stores per-run logs; defaults to ./artifacts/test_runs",
    )
    parser.add_argument(
        "--include-manual",
        action="store_true",
        help="include tests/manual/manual_test_*.py style files if they match discovery",
    )
    parser.add_argument(
        "--file",
        dest="files",
        action="append",
        default=[],
        help="run only the specified test file relative to --root; may be passed multiple times",
    )
    parser.add_argument("--marker-expression", default=None, help="pytest -m expression passed to each file run")
    parser.add_argument("--keyword-expression", default=None, help="pytest -k expression passed to each file run")
    parser.add_argument(
        "--python-executable",
        default=sys.executable,
        help="python executable used for child pytest processes; defaults to the current interpreter",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_argument_parser()
    args, extra_pytest_args = parser.parse_known_args(argv)

    root = Path(args.root).expanduser().resolve()
    if not root.is_dir():
        parser.error(f"test root does not exist: {root}")

    requested_files = resolve_requested_files(root, args.files)
    test_files = requested_files or discover_test_files(root, include_manual=bool(args.include_manual))
    if not test_files:
        print(f"no test files discovered under {root}", file=sys.stderr)
        return 5

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = Path(args.log_root).expanduser().resolve() / timestamp
    run_dir.mkdir(parents=True, exist_ok=True)

    print(f"discovered {len(test_files)} test files under {root}", flush=True)
    print(f"logs: {run_dir}", flush=True)

    results = run_suite(
        test_files,
        root=root,
        run_dir=run_dir,
        python_executable=args.python_executable,
        marker_expression=args.marker_expression,
        keyword_expression=args.keyword_expression,
        extra_pytest_args=extra_pytest_args,
    )
    summary_path = write_summary(results, root=root, run_dir=run_dir, args=args, extra_pytest_args=extra_pytest_args)

    counts: dict[str, int] = {}
    for item in results:
        counts[item.status] = counts.get(item.status, 0) + 1

    print("summary:", flush=True)
    for status in sorted(counts):
        print(f"  {status}: {counts[status]}", flush=True)
    print(f"  summary_json: {summary_path}", flush=True)

    return 0 if counts.get("failed", 0) == 0 and counts.get("interrupted", 0) == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
