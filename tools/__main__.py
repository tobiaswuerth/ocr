import importlib
import sys
from types import MappingProxyType
from typing import Protocol, cast

# Each check is imported only when it runs: the release jobs run the release checks on a bare Python, without the
# libraries the other checks need.
CHECKS = ("art", "core", "dead", "font", "imports", "package", "release", "shape", "twins")
MODULES = MappingProxyType(
    {
        "core": "check_core",
        "dead": "check_dead",
        "imports": "check_imports",
        "package": "check_package",
        "shape": "check_shape",
        "twins": "check_twins",
    }
)


class Check(Protocol):
    def main(self, argv: list[str], /) -> int: ...


def main(argv: list[str]) -> int:
    if not argv or argv[0] not in CHECKS:
        _ = sys.stderr.write(f"usage: python -m tools ({' | '.join(CHECKS)}) [arguments]\n")
        return 2
    check = cast("Check", cast("object", importlib.import_module(f"tools.{MODULES.get(argv[0], argv[0])}")))
    return check.main(argv[1:])


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
