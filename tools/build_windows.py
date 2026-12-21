"""Build a portable Windows --onedir PyInstaller bundle and release ZIP for PackNG."""

from __future__ import annotations

import argparse
import importlib.util
import shutil
import subprocess
import sys
import tomllib
import zipfile
from pathlib import Path

_BUNDLE_DIR_NAME: str = "PackNG"
_BUNDLE_DOCS: tuple[str, ...] = ("README.md", "SPEC.md")


def read_package_version(pyproject_path: Path) -> str:
    """Read the package version string from pyproject.toml.

    Args:
        pyproject_path: Path to the project's pyproject.toml file.

    Returns:
        The version string declared under ``[project].version``.

    Raises:
        FileNotFoundError: If pyproject_path does not exist.
        ValueError: If ``[project].version`` is missing or empty.
    """
    with pyproject_path.open("rb") as handle:
        data = tomllib.load(handle)
    project = data.get("project", {})
    version = project.get("version")
    if not isinstance(version, str) or not version.strip():
        raise ValueError(f"Missing [project].version in {pyproject_path}")
    return version.strip()


def build_pyinstaller_command(
    spec_path: Path,
    dist_dir: Path,
    work_dir: Path,
) -> list[str]:
    """Build the subprocess command that invokes PyInstaller cleanly.

    Args:
        spec_path: Path to the PyInstaller ``.spec`` file.
        dist_dir: Destination directory for the built bundle.
        work_dir: Temporary build work directory for PyInstaller.

    Returns:
        Command argument list suitable for ``subprocess.run``.
    """
    return [
        sys.executable,
        "-m",
        "PyInstaller",
        "--clean",
        "--noconfirm",
        "--distpath",
        str(dist_dir),
        "--workpath",
        str(work_dir),
        str(spec_path),
    ]


def copy_bundle_docs(bundle_dir: Path, repo_root: Path) -> None:
    """Copy top-level user documentation into the portable bundle directory.

    Args:
        bundle_dir: Built ``dist/PackNG`` folder.
        repo_root: Repository root containing documentation files.
    """
    for filename in _BUNDLE_DOCS:
        src = repo_root / filename
        if src.is_file():
            shutil.copy2(src, bundle_dir / filename)


def create_portable_zip(bundle_dir: Path, zip_path: Path) -> Path:
    """Archive a built ``--onedir`` bundle into a portable ZIP file.

    Args:
        bundle_dir: Directory to package (archived under its own folder name).
        zip_path: Destination ``.zip`` path.

    Returns:
        Path to the created ZIP archive.

    Raises:
        FileNotFoundError: If ``bundle_dir`` does not exist.
    """
    if not bundle_dir.is_dir():
        raise FileNotFoundError(f"Bundle directory not found: {bundle_dir}")

    zip_path.parent.mkdir(parents=True, exist_ok=True)
    files = sorted(path for path in bundle_dir.rglob("*") if path.is_file())
    with zipfile.ZipFile(
        zip_path,
        mode="w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=6,
    ) as archive:
        for file_path in files:
            arcname = f"{bundle_dir.name}/{file_path.relative_to(bundle_dir).as_posix()}"
            archive.write(file_path, arcname=arcname)
    return zip_path


def verify_frozen_cli(bundle_dir: Path, expected_version: str) -> None:
    """Run a quick smoke check against the frozen ``packng.exe`` binary.

    Args:
        bundle_dir: Directory containing the built executables.
        expected_version: Expected version substring reported by ``--version``.

    Raises:
        FileNotFoundError: If ``packng.exe`` is missing from ``bundle_dir``.
        RuntimeError: If the executable exits non-zero or reports the wrong version.
    """
    cli_exe = bundle_dir / "packng.exe"
    if not cli_exe.is_file():
        raise FileNotFoundError(f"Frozen CLI executable not found: {cli_exe}")

    result = subprocess.run(
        [str(cli_exe), "--version"],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"Frozen CLI smoke test failed (exit {result.returncode}): {result.stderr.strip()}"
        )
    if expected_version not in result.stdout:
        raise RuntimeError(
            f"Unexpected frozen CLI version output: {result.stdout.strip()!r}"
        )


def build_windows_release(
    repo_root: Path,
    output_dir: Path | None = None,
    *,
    skip_smoke_test: bool = False,
) -> Path:
    """Build the Windows ``--onedir`` bundle and create the portable release ZIP.

    Args:
        repo_root: Root directory of the PackNG repository.
        output_dir: Optional output directory (defaults to ``<repo_root>/dist``).
        skip_smoke_test: When True, skips executing ``packng.exe --version``.

    Returns:
        Path to the resulting portable ``.zip`` archive.

    Raises:
        RuntimeError: If PyInstaller is not installed or the build fails.
    """
    if importlib.util.find_spec("PyInstaller") is None:
        raise RuntimeError(
            'PyInstaller is not installed. Install build dependencies with: pip install ".[viewer,build]"'
        )

    version = read_package_version(repo_root / "pyproject.toml")
    dist_dir = output_dir if output_dir is not None else repo_root / "dist"
    work_dir = repo_root / "build" / "pyinstaller"
    spec_path = repo_root / "tools" / "packng.spec"

    cmd = build_pyinstaller_command(spec_path, dist_dir, work_dir)
    result = subprocess.run(cmd, cwd=repo_root, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"PyInstaller build failed with exit code {result.returncode}")

    bundle_dir = dist_dir / _BUNDLE_DIR_NAME
    copy_bundle_docs(bundle_dir, repo_root)
    if not skip_smoke_test:
        verify_frozen_cli(bundle_dir, version)

    zip_path = dist_dir / f"PackNG-{version}-win64.zip"
    return create_portable_zip(bundle_dir, zip_path)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for building the Windows portable PackNG bundle."""
    parser = argparse.ArgumentParser(
        description="Build the portable Windows PackNG PyInstaller bundle and ZIP archive."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Destination directory for built outputs (default: ./dist).",
    )
    parser.add_argument(
        "--skip-smoke-test",
        action="store_true",
        help="Skip executing the built packng.exe --version check.",
    )
    args = parser.parse_args(argv)

    repo_root = Path(__file__).resolve().parent.parent
    zip_path = build_windows_release(
        repo_root,
        output_dir=args.output_dir,
        skip_smoke_test=args.skip_smoke_test,
    )
    print(f"Built portable Windows release archive: {zip_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
