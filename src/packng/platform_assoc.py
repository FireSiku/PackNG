"""Per-user Windows file association helpers for .packng archives (no admin required)."""

from __future__ import annotations

import ctypes
import logging
import sys
from pathlib import Path

logger = logging.getLogger(__name__)

_EXTENSION: str = ".packng"
_PROG_ID: str = "PackNG.Archive"
_FILE_DESC: str = "PackNG Layered Image Archive"
_SHCNE_ASSOCCHANGED: int = 0x08000000
_SHCNF_IDLIST: int = 0x0000


def is_association_supported() -> bool:
    """Return True when per-user OS file association management is supported."""
    return sys.platform == "win32"


def is_frozen_executable() -> bool:
    """Return True when running inside a frozen executable bundle (e.g., PyInstaller)."""
    return bool(getattr(sys, "frozen", False))


def build_viewer_command(
    executable: str | None = None,
    *,
    frozen: bool | None = None,
) -> str:
    """Build the Windows shell open command launching PackNG Viewer without a console.

    Args:
        executable: Optional path to the viewer executable or Python interpreter
            (defaults to sys.executable).
        frozen: Optional override for frozen-executable detection. When True,
            emits a direct executable invocation instead of ``-m packng.viewer.launcher``.

    Returns:
        Formatted command string accepting a file path as %1.
    """
    use_frozen = is_frozen_executable() if frozen is None else frozen
    exe_path = Path(executable if executable is not None else sys.executable)
    if use_frozen:
        return f'"{exe_path}" "%1"'
    pythonw = exe_path.with_name("pythonw.exe")
    runner = pythonw if pythonw.exists() else exe_path
    return f'"{runner}" -m packng.viewer.launcher "%1"'


def _is_valid_viewer_command(command: str) -> bool:
    cmd_lower = command.lower()
    if "packng.viewer.launcher" in cmd_lower or "packng.viewer.app" in cmd_lower:
        return True
    if "%1" not in command:
        return False
    current_exe = Path(sys.executable).name.lower()
    if is_frozen_executable() and current_exe in cmd_lower:
        return True
    return "packng" in cmd_lower and ".exe" in cmd_lower


def is_packng_associated() -> bool:
    """Return True if .packng is currently associated with PackNG.Archive in HKCU."""
    if not is_association_supported():
        return False
    import winreg

    try:
        with winreg.OpenKey(
            winreg.HKEY_CURRENT_USER, rf"Software\Classes\{_EXTENSION}"
        ) as ext_key:
            prog_id, _ = winreg.QueryValueEx(ext_key, "")
        if prog_id != _PROG_ID:
            return False
        with winreg.OpenKey(
            winreg.HKEY_CURRENT_USER,
            rf"Software\Classes\{_PROG_ID}\shell\open\command",
        ) as cmd_key:
            command, _ = winreg.QueryValueEx(cmd_key, "")
        return _is_valid_viewer_command(str(command))
    except OSError:
        return False


def register_packng_association(
    executable: str | None = None,
    *,
    frozen: bool | None = None,
) -> None:
    """Register .packng file association for the current Windows user (HKCU).

    Args:
        executable: Optional viewer executable or Python interpreter override.
        frozen: Optional override for frozen-executable command formatting.

    Raises:
        RuntimeError: If invoked on a non-Windows platform.
        OSError: If writing to HKCU registry fails.
    """
    if not is_association_supported():
        raise RuntimeError("OS file association registration is only supported on Windows")
    import winreg

    command = build_viewer_command(executable, frozen=frozen)
    with winreg.CreateKey(
        winreg.HKEY_CURRENT_USER, rf"Software\Classes\{_EXTENSION}"
    ) as ext_key:
        winreg.SetValueEx(ext_key, "", 0, winreg.REG_SZ, _PROG_ID)

    with winreg.CreateKey(
        winreg.HKEY_CURRENT_USER, rf"Software\Classes\{_PROG_ID}"
    ) as prog_key:
        winreg.SetValueEx(prog_key, "", 0, winreg.REG_SZ, _FILE_DESC)

    with winreg.CreateKey(
        winreg.HKEY_CURRENT_USER,
        rf"Software\Classes\{_PROG_ID}\shell\open\command",
    ) as cmd_key:
        winreg.SetValueEx(cmd_key, "", 0, winreg.REG_SZ, command)

    _notify_shell_assoc_changed()


def unregister_packng_association() -> None:
    """Remove per-user .packng file association keys from HKCU on Windows.

    Raises:
        RuntimeError: If invoked on a non-Windows platform.
    """
    if not is_association_supported():
        raise RuntimeError("OS file association management is only supported on Windows")
    import winreg

    subkeys = [
        rf"Software\Classes\{_PROG_ID}\shell\open\command",
        rf"Software\Classes\{_PROG_ID}\shell\open",
        rf"Software\Classes\{_PROG_ID}\shell",
        rf"Software\Classes\{_PROG_ID}",
        rf"Software\Classes\{_EXTENSION}",
    ]
    for subkey in subkeys:
        try:
            winreg.DeleteKey(winreg.HKEY_CURRENT_USER, subkey)
        except FileNotFoundError:
            continue
        except OSError as exc:
            logger.warning("Could not remove registry key %s: %s", subkey, exc)

    _notify_shell_assoc_changed()


def _notify_shell_assoc_changed() -> None:
    try:
        shell32 = ctypes.windll.shell32  # type: ignore[attr-defined]
        shell32.SHChangeNotify(_SHCNE_ASSOCCHANGED, _SHCNF_IDLIST, None, None)
    except (AttributeError, OSError) as exc:
        logger.warning("SHChangeNotify failed: %s", exc)
