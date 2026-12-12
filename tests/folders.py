import ctypes
import os
import stat
from collections.abc import Callable, Generator
from contextlib import contextmanager
from pathlib import Path
from types import MappingProxyType
from typing import cast

REFUSING = "D:(D;;0x2;;;WD)(A;OICI;FA;;;WD)"
OPEN = "D:(A;OICI;FA;;;WD)"
DACL = 4
NOT_SECURED = "could not change who may add files to {}"


def _secured(folder: Path, sddl: str) -> None:
    advapi = ctypes.CDLL("advapi32")
    convert = cast("Callable[..., int]", advapi.ConvertStringSecurityDescriptorToSecurityDescriptorW)
    secure = cast("Callable[..., int]", advapi.SetFileSecurityW)
    free = cast("Callable[..., int]", ctypes.CDLL("kernel32").LocalFree)
    descriptor = ctypes.c_void_p()
    if not convert(ctypes.c_wchar_p(sddl), 1, ctypes.byref(descriptor), None):
        raise OSError(NOT_SECURED.format(folder))
    try:
        if not secure(ctypes.c_wchar_p(str(folder)), DACL, descriptor):
            raise OSError(NOT_SECURED.format(folder))
    finally:
        _ = free(descriptor)


def _windows(folder: Path) -> Callable[[], None]:
    _secured(folder, REFUSING)
    return lambda: _secured(folder, OPEN)


def _posix(folder: Path) -> Callable[[], None]:
    mode = folder.stat().st_mode
    folder.chmod(stat.S_IRUSR | stat.S_IXUSR)
    return lambda: folder.chmod(mode)


REFUSE = MappingProxyType({"nt": _windows, "posix": _posix})


@contextmanager
def refusing_new_files(folder: Path) -> Generator[Path]:
    restore = REFUSE[os.name](folder)
    try:
        yield folder
    finally:
        restore()
