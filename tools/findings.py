import sys
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

PYTHON_ROOTS = ("src", "tests", "tools", "noxfile.py")
ROOT = Path(__file__).resolve().parents[1]

type Check = Callable[[str, str], Iterable[Finding]]


@dataclass(frozen=True, slots=True)
class Finding:
    path: str
    line: int
    problem: str


SKIPPED = frozenset({"__pycache__"})


def _under(root: Path) -> list[Path]:
    if root.is_file():
        return [root]
    return [path for path in root.rglob("*") if path.is_file() and not SKIPPED.intersection(path.parts)]


def listed(roots: Iterable[str], top: Path = ROOT) -> list[str]:
    return sorted(path.relative_to(top).as_posix() for root in roots for path in _under(top / root))


def files(roots: Iterable[str], suffixes: tuple[str, ...], top: Path = ROOT) -> list[str]:
    asked = list(roots)
    names = [name for name in listed(asked, top) if Path(name).suffix in suffixes]
    if not names:
        message = f"there is no {' or '.join(suffixes)} file under {', '.join(asked)} in {top}"
        raise FileNotFoundError(message)
    return names


def read(name: str, top: Path = ROOT) -> str:
    return (top / name).read_text(encoding="utf-8")


def sources(roots: Iterable[str]) -> dict[str, str]:
    return {name: read(name) for name in files(roots, (".py",))}


def found(check: Check, roots: Iterable[str], suffixes: tuple[str, ...] = (".py",)) -> tuple[Finding, ...]:
    return tuple(finding for name in files(roots, suffixes) for finding in check(name, read(name)))


def report(findings: Iterable[Finding], remedy: str) -> int:
    shown = [f"{finding.path}:{finding.line}: {finding.problem}" for finding in findings]
    _ = sys.stdout.write("".join(f"{line}\n" for line in shown))
    if shown:
        _ = sys.stdout.write(f"\n{len(shown)} found. {remedy}\n")
    return 1 if shown else 0
