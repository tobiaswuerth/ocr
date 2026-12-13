import os
import stat
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

from ocrlayer.core.naming import is_output, is_pdf, output_of

MISSING = "does not exist"
NOT_PDF = "is not a PDF"
IS_OUTPUT = "is an OCR output itself"
HAS_OUTPUT = "has an OCR output already ({})"
UNLISTED = "has a folder that cannot be listed ({})"
UNREACHABLE = "cannot be looked up ({})"


@dataclass(frozen=True, slots=True)
class Candidate:
    path: Path
    key: Path


@dataclass(frozen=True, slots=True)
class Skip:
    path: Path
    reason: str


@dataclass(frozen=True, slots=True)
class Problem:
    path: Path
    problem: str


type Discovered = Candidate | Skip | Problem


type Walk = Callable[..., Iterator[tuple[str, list[str], list[str]]]]


def has_output(source: Path) -> bool:
    try:
        return stat.S_ISREG(output_of(source).stat().st_mode)
    except OSError:
        # A path the system cannot even look up (a name too long, say) holds no output; writing it fails with the
        # reason. Python 3.12's Path.is_file raises on some of these where 3.14's returns False.
        return False


def _file(path: Path) -> Discovered:
    if is_output(path):
        return Skip(path, IS_OUTPUT)
    if has_output(path):
        return Skip(path, HAS_OUTPUT.format(output_of(path).name))
    return Candidate(path, path)


def _folder(folder: Path, walk: Walk) -> Iterator[Discovered]:
    errors: list[OSError] = []
    for root, folders, names in walk(folder, onerror=errors.append):
        folders.sort()
        for name in sorted(names):
            path = Path(root, name)
            if is_pdf(path) and not is_output(path):
                yield _file(path)
    for error in errors:
        yield Problem(folder, UNLISTED.format(error))


def _reason(error: Exception) -> str:
    return error.strerror if isinstance(error, OSError) and error.strerror else str(error)


def _given(path: Path, walk: Walk) -> Iterator[Discovered]:
    try:
        mode = path.stat().st_mode
    except (FileNotFoundError, NotADirectoryError):
        yield Problem(path, MISSING)
        return
    except OSError as error:
        yield Problem(path, UNREACHABLE.format(_reason(error)))
        return
    if stat.S_ISDIR(mode):
        yield from _folder(path, walk)
    elif not is_pdf(path):
        yield Problem(path, NOT_PDF)
    else:
        yield _file(path)


def identity(path: Path) -> Path:
    return Path(os.path.normcase(path.resolve(strict=True)))


def discovered(paths: Iterable[Path], walk: Walk = os.walk) -> Iterator[Discovered]:
    seen: set[Path] = set()
    for path in paths:
        for found in _given(path.absolute(), walk):
            try:
                key = Path(os.path.normcase(found.path)) if isinstance(found, Problem) else identity(found.path)
            except (OSError, RuntimeError) as error:  # a link that leads back to itself: RuntimeError on Python 3.12
                yield Problem(found.path, UNREACHABLE.format(_reason(error)))
                continue
            if key not in seen:
                seen.add(key)
                yield Candidate(found.path, key) if isinstance(found, Candidate) else found
