import atexit
import os
import shutil
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

# Tests run in a home of their own, and a guard fails any test that opens a PDF outside the temporary folders or
# lists a folder of the real home: what ocr-layers reads there is someone's documents. Python's audit hooks see what
# Python opens and lists, which is what pikepdf and the folder walk do before any PDF is read.

# Worker processes inherit the home of their own: the real one is handed down beside it.
REAL = "OCRLAYER_TESTS_REAL_HOME"
REAL_HOME = Path(os.environ.get(REAL) or Path.home())
TEMPORARY = Path(tempfile.gettempdir())
REPOSITORY = Path(__file__).resolve().parents[2]
# The model's weights and compiled kernels are public: the gpu session reads them where they lie.
MODELS = Path(
    os.environ.get("HF_HOME") or Path(os.environ.get("XDG_CACHE_HOME") or REAL_HOME / ".cache") / "huggingface"
)
KERNELS = Path(os.environ.get("TRITON_CACHE_DIR") or REAL_HOME / ".triton" / "cache")
HOMES = ("HOME", "USERPROFILE")
LISTINGS = frozenset({"os.listdir", "os.scandir"})
PDF = ".pdf"


class StoreTouchedError(RuntimeError):
    pass


def _normal(path: object) -> str | None:
    if isinstance(path, os.PathLike | str):
        named = os.fspath(path)
        return os.path.normcase(Path(named).absolute()) if isinstance(named, str) else None
    return None


def _within(path: str, roots: tuple[str, ...]) -> bool:
    return any(path == root or path.startswith(root.rstrip(os.sep) + os.sep) for root in roots)


@dataclass(slots=True)
class Guard:
    temporary: tuple[str, ...]
    home: tuple[str, ...]
    known: tuple[str, ...]
    above: frozenset[str]
    found: list[str] = field(default_factory=list[str])

    def __call__(self, event: str, arguments: tuple[object, ...]) -> None:
        path = _normal(arguments[0]) if arguments else None
        if path is None:
            return
        opened_pdf = event == "open" and path.endswith(PDF) and not _within(path, self.temporary)
        # A folder above a known one only names what it holds: tools walk up to find their roots.
        listed_home = (
            event in LISTINGS and _within(path, self.home) and not _within(path, self.known) and path not in self.above
        )
        if opened_pdf or listed_home:
            self.found.append(f"{event.removeprefix('os.')} {arguments[0]}")
            raise StoreTouchedError(self.found[-1])

    def taken(self) -> list[str]:
        found, self.found = self.found, []
        return found


def _normals(*paths: object) -> tuple[str, ...]:
    return tuple(normal for path in paths if (normal := _normal(path)) is not None)


def _home_of_its_own() -> None:
    home = tempfile.mkdtemp(prefix="ocrlayer-home-")
    _ = atexit.register(shutil.rmtree, home, ignore_errors=True)
    _ = os.environ.setdefault(REAL, str(REAL_HOME))
    os.environ.update(dict.fromkeys(HOMES, home))
    _ = os.environ.setdefault("HF_HOME", str(MODELS))
    _ = os.environ.setdefault("TRITON_CACHE_DIR", str(KERNELS))


def _known() -> tuple[str, ...]:
    # A Python that uv installed is named through a link to its version: imports list the folders the link leads to.
    places = (TEMPORARY, REPOSITORY, sys.prefix, sys.base_prefix, sys.exec_prefix, MODELS, KERNELS, *sys.path)
    return _normals(*places, *(Path(place).resolve() for place in places if place))


def _above(known: tuple[str, ...]) -> frozenset[str]:
    return frozenset(os.path.normcase(parent) for place in known for parent in Path(place).parents)


_home_of_its_own()
KNOWN = _known()
# The temporary folder by the name tempfile gives and by the one the system resolves it to: /var and /private/var on
# macOS, a short 8.3 name and the long one on Windows.
GUARD = Guard(_normals(TEMPORARY, TEMPORARY.resolve()), _normals(REAL_HOME), KNOWN, _above(KNOWN))
sys.addaudithook(GUARD)
