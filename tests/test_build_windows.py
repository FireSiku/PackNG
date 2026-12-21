"""Unit tests for the Windows PyInstaller release build helper."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
import zipfile
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest


def _load_build_windows_module() -> ModuleType:
    script_path = Path(__file__).resolve().parents[1] / "tools" / "build_windows.py"
    spec = importlib.util.spec_from_file_location("build_windows", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_read_package_version_reads_project_pyproject() -> None:
    build_windows = _load_build_windows_module()
    repo_root = Path(__file__).resolve().parents[1]
    version = build_windows.read_package_version(repo_root / "pyproject.toml")
    assert version == "0.1.0"


def test_read_package_version_raises_when_missing(outputs_root: Path) -> None:
    build_windows = _load_build_windows_module()
    bad_toml = outputs_root / "build_windows_test" / "bad_pyproject.toml"
    bad_toml.parent.mkdir(parents=True, exist_ok=True)
    bad_toml.write_text("[project]\nname = 'packng'\n", encoding="utf-8")

    with pytest.raises(ValueError, match="version"):
        build_windows.read_package_version(bad_toml)


def test_build_pyinstaller_command_uses_clean_onedir_flags(outputs_root: Path) -> None:
    build_windows = _load_build_windows_module()
    spec = outputs_root / "packng.spec"
    dist_dir = outputs_root / "dist"
    work_dir = outputs_root / "work"

    cmd = build_windows.build_pyinstaller_command(spec, dist_dir, work_dir)
    assert cmd[1:5] == ["-m", "PyInstaller", "--clean", "--noconfirm"]
    assert str(dist_dir) in cmd
    assert str(work_dir) in cmd
    assert cmd[-1] == str(spec)


def test_copy_bundle_docs_and_create_portable_zip(outputs_root: Path) -> None:
    build_windows = _load_build_windows_module()
    base = outputs_root / "build_windows_zip_case"
    fake_repo = base / "repo"
    bundle_dir = base / "dist" / "PackNG"
    (bundle_dir / "_internal").mkdir(parents=True, exist_ok=True)
    fake_repo.mkdir(parents=True, exist_ok=True)

    (fake_repo / "README.md").write_text("# PackNG\n", encoding="utf-8")
    (fake_repo / "SPEC.md").write_text("# Spec\n", encoding="utf-8")
    (bundle_dir / "PackNGViewer.exe").write_bytes(b"viewer")
    (bundle_dir / "packng.exe").write_bytes(b"cli")
    (bundle_dir / "_internal" / "runtime.dll").write_bytes(b"dll")

    build_windows.copy_bundle_docs(bundle_dir, fake_repo)
    zip_path = build_windows.create_portable_zip(
        bundle_dir, base / "dist" / "PackNG-0.1.0-win64.zip"
    )

    assert zip_path.is_file()
    with zipfile.ZipFile(zip_path, "r") as archive:
        names = set(archive.namelist())
    assert names == {
        "PackNG/PackNGViewer.exe",
        "PackNG/README.md",
        "PackNG/SPEC.md",
        "PackNG/_internal/runtime.dll",
        "PackNG/packng.exe",
    }


def test_verify_frozen_cli_checks_exit_code_and_version(
    outputs_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    build_windows = _load_build_windows_module()
    bundle_dir = outputs_root / "build_windows_smoke"
    bundle_dir.mkdir(parents=True, exist_ok=True)
    (bundle_dir / "packng.exe").write_bytes(b"")

    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *_args, **_kwargs: SimpleNamespace(
            returncode=0, stdout="packng 0.1.0\n", stderr=""
        ),
    )
    build_windows.verify_frozen_cli(bundle_dir, "0.1.0")

    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *_args, **_kwargs: SimpleNamespace(
            returncode=1, stdout="", stderr="boom"
        ),
    )
    with pytest.raises(RuntimeError, match="smoke test failed"):
        build_windows.verify_frozen_cli(bundle_dir, "0.1.0")


def test_build_windows_release_requires_pyinstaller(
    outputs_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    build_windows = _load_build_windows_module()
    monkeypatch.setattr(importlib.util, "find_spec", lambda _name: None)
    with pytest.raises(RuntimeError, match="PyInstaller is not installed"):
        build_windows.build_windows_release(outputs_root)
