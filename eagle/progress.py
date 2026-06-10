import os
import sys
from pathlib import Path
from typing import Optional, TextIO

from tqdm import tqdm

_DISABLE_VALUES = {"0", "false", "off", "disable", "disabled", "no"}
_ENABLE_VALUES = {"1", "true", "on", "enable", "enabled", "yes"}

def _stderr_is_tty() -> bool:
    stream = getattr(sys, "stderr", None)
    isatty = getattr(stream, "isatty", None)
    if callable(isatty):
        try:
            return bool(isatty())
        except Exception:
            return False
    return False

def _resolve_progress_disable(explicit_disable: Optional[bool]) -> bool:
    env_value = os.environ.get("EAGLE_TQDM")
    if env_value is not None:
        normalized = env_value.strip().lower()
        if normalized in _DISABLE_VALUES:
            return True
        if normalized in _ENABLE_VALUES:
            return bool(explicit_disable)

    auto_disable = not _stderr_is_tty()
    if explicit_disable is None:
        return auto_disable
    return bool(explicit_disable or auto_disable)


def _open_progress_log_file() -> Optional[TextIO]:
    log_path = os.environ.get("EAGLE_TQDM_LOG")
    if not log_path:
        return None
    path = Path(log_path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    return path.open("a", encoding="utf-8", buffering=1)

def progress(*args, **kwargs):
    explicit_disable = kwargs.pop("disable", None)
    log_file = _open_progress_log_file()
    if log_file is not None:
        kwargs["file"] = log_file
        kwargs.setdefault("dynamic_ncols", False)
        disable = bool(explicit_disable)
    else:
        disable = _resolve_progress_disable(explicit_disable)

    bar = tqdm(*args, disable=disable, **kwargs)
    if log_file is None:
        return bar

    original_close = bar.close

    def close_with_log():
        try:
            original_close()
        finally:
            log_file.close()

    bar.close = close_with_log
    return bar
