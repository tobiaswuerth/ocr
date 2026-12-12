import sys
from types import MappingProxyType

from tools import art, check_dead, check_imports, check_package, check_shape, check_twins, font, release

CHECKS = MappingProxyType(
    {
        "art": art.main,
        "dead": check_dead.main,
        "font": font.main,
        "imports": check_imports.main,
        "package": check_package.main,
        "release": release.main,
        "shape": check_shape.main,
        "twins": check_twins.main,
    }
)


def main(argv: list[str]) -> int:
    if not argv or argv[0] not in CHECKS:
        _ = sys.stderr.write(f"usage: python -m tools ({' | '.join(CHECKS)}) [arguments]\n")
        return 2
    return CHECKS[argv[0]](argv[1:])


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
