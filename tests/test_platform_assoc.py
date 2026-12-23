"""Unit tests for per-user Windows .packng file association helpers (mocked winreg)."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from packng import platform_assoc


class _FakeRegKey:
    def __init__(self, path: str, store: dict[str, dict[str, str]]) -> None:
        self.path = path
        self.store = store

    def __enter__(self) -> _FakeRegKey:
        return self

    def __exit__(self, *_args: object) -> None:
        return None


def _make_fake_winreg(store: dict[str, dict[str, str]]) -> SimpleNamespace:
    def create_key(_root: int, subkey: str) -> _FakeRegKey:
        parts = subkey.split("\\")
        for idx in range(1, len(parts) + 1):
            store.setdefault("\\".join(parts[:idx]), {})
        return _FakeRegKey(subkey, store)

    def open_key(_root: int, subkey: str) -> _FakeRegKey:
        if subkey not in store:
            raise FileNotFoundError(subkey)
        return _FakeRegKey(subkey, store)

    def set_value_ex(key: _FakeRegKey, name: str, _res: int, _typ: int, val: str) -> None:
        key.store[key.path][name] = val

    def query_value_ex(key: _FakeRegKey, name: str) -> tuple[str, int]:
        if name not in key.store[key.path]:
            raise FileNotFoundError(name)
        return key.store[key.path][name], 1

    def delete_key(_root: int, subkey: str) -> None:
        if subkey not in store:
            raise FileNotFoundError(subkey)
        prefix = f"{subkey}\\"
        if any(existing.startswith(prefix) for existing in store):
            raise OSError(f"Cannot delete non-empty key: {subkey}")
        del store[subkey]

    return SimpleNamespace(
        HKEY_CURRENT_USER=1,
        REG_SZ=1,
        CreateKey=create_key,
        OpenKey=open_key,
        SetValueEx=set_value_ex,
        QueryValueEx=query_value_ex,
        DeleteKey=delete_key,
    )


def test_build_viewer_command_prefers_pythonw_when_present(outputs_root: Path) -> None:
    fake_dir = outputs_root / "fake_py_bin"
    fake_dir.mkdir(parents=True, exist_ok=True)
    py_exe = fake_dir / "python.exe"
    pyw_exe = fake_dir / "pythonw.exe"
    py_exe.write_bytes(b"")
    pyw_exe.write_bytes(b"")

    cmd = platform_assoc.build_viewer_command(str(py_exe))
    assert str(pyw_exe) in cmd
    assert "-m packng.viewer.launcher" in cmd
    assert '"%1"' in cmd


def test_register_check_and_unregister_association_with_mocked_winreg(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store: dict[str, dict[str, str]] = {}
    fake_winreg = _make_fake_winreg(store)
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setitem(sys.modules, "winreg", fake_winreg)
    monkeypatch.setattr(platform_assoc, "_notify_shell_assoc_changed", lambda: None)

    assert platform_assoc.is_packng_associated() is False

    platform_assoc.register_packng_association(r"C:\Python313\python.exe")
    assert platform_assoc.is_packng_associated() is True
    assert store[r"Software\Classes\.packng"][""] == "PackNG.Archive"
    ext_thumb_key = (
        r"Software\Classes\.packng\ShellEx\{E357FCCD-A995-4576-B01F-234630154E96}"
    )
    prog_thumb_key = (
        r"Software\Classes\PackNG.Archive\ShellEx\{E357FCCD-A995-4576-B01F-234630154E96}"
    )
    expected_clsid = "{C7657C4A-9F68-40fa-A4DF-96BC08EB3551}"
    assert store[ext_thumb_key][""] == expected_clsid
    assert store[prog_thumb_key][""] == expected_clsid

    platform_assoc.unregister_packng_association()
    assert platform_assoc.is_packng_associated() is False
    assert r"Software\Classes\.packng" not in store
    assert r"Software\Classes\PackNG.Archive" not in store
    assert ext_thumb_key not in store
    assert prog_thumb_key not in store


def test_non_windows_raises_clean_runtime_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    assert platform_assoc.is_association_supported() is False
    assert platform_assoc.is_packng_associated() is False
    with pytest.raises(RuntimeError, match="Windows"):
        platform_assoc.register_packng_association()


def test_build_viewer_command_frozen_uses_direct_executable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    viewer_exe = r"C:\Apps\PackNG\PackNGViewer.exe"
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", viewer_exe)

    cmd = platform_assoc.build_viewer_command()
    assert cmd == f'"{viewer_exe}" "%1"'
    assert "-m packng" not in cmd


def test_register_and_check_frozen_association_with_mocked_winreg(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store: dict[str, dict[str, str]] = {}
    fake_winreg = _make_fake_winreg(store)
    viewer_exe = r"C:\Apps\PackNG\PackNGViewer.exe"
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", viewer_exe)
    monkeypatch.setitem(sys.modules, "winreg", fake_winreg)
    monkeypatch.setattr(platform_assoc, "_notify_shell_assoc_changed", lambda: None)

    assert platform_assoc.is_packng_associated() is False

    platform_assoc.register_packng_association()
    assert platform_assoc.is_packng_associated() is True
    assert (
        store[r"Software\Classes\PackNG.Archive\shell\open\command"][""]
        == f'"{viewer_exe}" "%1"'
    )

    store[r"Software\Classes\PackNG.Archive\shell\open\command"][""] = (
        r'"C:\Windows\notepad.exe" "%1"'
    )
    assert platform_assoc.is_packng_associated() is False


def test_missing_thumbnail_shellex_reports_not_associated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store: dict[str, dict[str, str]] = {}
    fake_winreg = _make_fake_winreg(store)
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setitem(sys.modules, "winreg", fake_winreg)
    monkeypatch.setattr(platform_assoc, "_notify_shell_assoc_changed", lambda: None)

    platform_assoc.register_packng_association(r"C:\Python313\python.exe")
    assert platform_assoc.is_packng_associated() is True

    del store[
        r"Software\Classes\.packng\ShellEx\{E357FCCD-A995-4576-B01F-234630154E96}"
    ]
    assert platform_assoc.is_packng_associated() is False


def test_notify_file_updated_windows_and_non_windows(
    monkeypatch: pytest.MonkeyPatch,
    outputs_root: Path,
) -> None:
    target = outputs_root / "notify_sample.packng"
    calls: list[tuple[int, int, str, object]] = []

    class _FakeShell32:
        def SHChangeNotify(
            self,
            event_id: int,
            flags: int,
            item1: object,
            item2: object,
        ) -> None:
            value = getattr(item1, "value", "")
            calls.append((event_id, flags, str(value), item2))

    monkeypatch.setattr(sys, "platform", "linux")
    platform_assoc.notify_file_updated(target)
    assert calls == []

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(
        platform_assoc.ctypes,
        "windll",
        SimpleNamespace(shell32=_FakeShell32()),
        raising=False,
    )
    platform_assoc.notify_file_updated(target)
    assert len(calls) == 1
    assert calls[0][0] == 0x00002000
    assert calls[0][1] == 0x0005
    assert calls[0][2] == str(target.resolve())
    assert calls[0][3] is None
