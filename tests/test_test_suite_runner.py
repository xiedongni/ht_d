from __future__ import annotations

from argparse import Namespace
from pathlib import Path

from src.testing.test_suite_runner import TestFileResult
from src.testing.test_suite_runner import (
    build_pytest_command,
    discover_test_files,
    resolve_requested_files,
    run_suite,
    write_summary,
)


def test_discover_test_files_excludes_manual_by_default(tmp_path: Path):
    tests_root = tmp_path / "tests"
    (tests_root / "unit").mkdir(parents=True, exist_ok=True)
    (tests_root / "manual").mkdir(parents=True, exist_ok=True)
    (tests_root / "unit" / "test_alpha.py").write_text("def test_alpha():\n    assert True\n", encoding="utf-8")
    (tests_root / "manual" / "manual_test_beta.py").write_text("def test_beta():\n    assert True\n", encoding="utf-8")

    discovered = discover_test_files(tests_root)
    discovered_with_manual = discover_test_files(tests_root, include_manual=True)

    assert [path.name for path in discovered] == ["test_alpha.py"]
    assert [path.name for path in discovered_with_manual] == ["manual_test_beta.py", "test_alpha.py"]


def test_build_pytest_command_uses_unique_isolation_paths(tmp_path: Path):
    test_file = tmp_path / "tests" / "test_demo.py"
    test_file.parent.mkdir(parents=True, exist_ok=True)
    test_file.write_text("def test_demo():\n    assert True\n", encoding="utf-8")
    basetemp = tmp_path / "basetemp" / "demo"
    junit_xml_path = tmp_path / "junit" / "demo.xml"

    command = build_pytest_command(
        test_file,
        basetemp=basetemp,
        junit_xml_path=junit_xml_path,
        python_executable="/usr/bin/python3",
        marker_expression="not remote_cluster",
        keyword_expression="demo",
        extra_pytest_args=["--disable-warnings"],
    )

    assert command[:4] == ["/usr/bin/python3", "-m", "pytest", "-q"]
    assert "--basetemp" in command
    assert str(basetemp) in command
    assert f"--junitxml={junit_xml_path}" in command
    assert command[-1] == "--disable-warnings"


def test_resolve_requested_files_is_relative_to_root_and_deduplicates(tmp_path: Path):
    tests_root = tmp_path / "tests"
    tests_root.mkdir(parents=True, exist_ok=True)
    file_path = tests_root / "test_demo.py"
    file_path.write_text("def test_demo():\n    assert True\n", encoding="utf-8")

    resolved = resolve_requested_files(tests_root, ["test_demo.py", "test_demo.py"])

    assert resolved == [file_path.resolve()]


def test_resolve_requested_files_accepts_repo_relative_paths(tmp_path: Path, monkeypatch):
    tests_root = tmp_path / "tests"
    tests_root.mkdir(parents=True, exist_ok=True)
    nested = tests_root / "rayexp" / "test_demo.py"
    nested.parent.mkdir(parents=True, exist_ok=True)
    nested.write_text("def test_demo():\n    assert True\n", encoding="utf-8")

    monkeypatch.setattr("src.testing.test_suite_runner.REPO_ROOT", tmp_path)
    resolved = resolve_requested_files(tests_root, ["tests/rayexp/test_demo.py"])

    assert resolved == [nested.resolve()]


def test_run_suite_continues_after_failures_and_writes_summary(tmp_path: Path):
    tests_root = tmp_path / "tests"
    tests_root.mkdir(parents=True, exist_ok=True)
    first = tests_root / "test_first.py"
    second = tests_root / "test_second.py"
    first.write_text("def test_first():\n    assert True\n", encoding="utf-8")
    second.write_text("def test_second():\n    assert True\n", encoding="utf-8")
    run_dir = tmp_path / "artifacts" / "test_runs" / "run-001"

    def _fake_executor(test_file: Path, **_kwargs) -> TestFileResult:
        failed = test_file.name == "test_first.py"
        return TestFileResult(
            path=str(test_file.relative_to(tests_root)),
            command=["python", "-m", "pytest", str(test_file)],
            returncode=1 if failed else 0,
            duration_seconds=0.123,
            status="failed" if failed else "passed",
            log_path=str(run_dir / "logs" / f"{test_file.stem}.log"),
            junit_xml_path=str(run_dir / "junit" / f"{test_file.stem}.xml"),
        )

    results = run_suite(
        [first, second],
        root=tests_root,
        run_dir=run_dir,
        executor=_fake_executor,
    )

    assert [item.status for item in results] == ["failed", "passed"]

    summary_path = write_summary(
        results,
        root=tests_root,
        run_dir=run_dir,
        args=Namespace(
            include_manual=False,
            marker_expression=None,
            keyword_expression=None,
            python_executable="python",
        ),
        extra_pytest_args=[],
    )

    summary = summary_path.read_text(encoding="utf-8")
    assert "test_first.py" in summary
    assert "test_second.py" in summary
    assert "\"failed\": 1" in summary
    assert "\"passed\": 1" in summary
