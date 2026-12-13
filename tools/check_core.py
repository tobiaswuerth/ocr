import ast
from collections.abc import Iterator
from types import MappingProxyType

from tools.findings import Finding, found, report

SOURCE = "src/ocrlayer/core"
PROJECT = "ocrlayer"
# The core is pure: it may import these standard-library modules whole, and of the modules below them only the names
# listed. Everything else, the rest of the standard library included, is refused until it is listed here.
CORE_MODULES = frozenset(
    {"__future__", "collections.abc", "dataclasses", "enum", "html", "math", "re", "textwrap", "typing", "unicodedata"}
)
CORE_NAMES = MappingProxyType(
    {
        "html.parser": frozenset({"HTMLParser"}),
        "pathlib": frozenset({"PurePath", "PurePosixPath", "PureWindowsPath"}),
    }
)
IO_BUILTINS = frozenset({"open", "print", "input", "exec", "eval", "compile", "__import__", "breakpoint"})
REMEDY = (
    "The core does no I/O: move what needs it into an adapter (pdf, inference, app or interfaces), or, for a "
    "standard-library module or name that does none, list it in CORE_MODULES or CORE_NAMES in tools/check_core.py."
)


def _imported(tree: ast.Module) -> Iterator[tuple[int, str, str | None]]:
    for node in ast.walk(tree):
        match node:
            case ast.Import(names=names):
                yield from ((node.lineno, alias.name, None) for alias in names)
            case ast.ImportFrom(module=str(module), names=names, level=0):
                yield from ((node.lineno, module, alias.name) for alias in names)
            case _:
                pass


def _permitted(module: str, name: str | None) -> bool:
    if name is None:
        return module in CORE_MODULES
    inner = f"{module}.{name}"
    if inner in CORE_MODULES or inner in CORE_NAMES:
        return inner in CORE_MODULES
    return module in CORE_MODULES or name in CORE_NAMES.get(module, ())


def core(path: str, source: str) -> tuple[Finding, ...]:
    tree = ast.parse(source)
    imports = (
        Finding(
            path,
            line,
            f"the core imports {module if name is None else f'{module}.{name}'}, which is not on the core's allowlist",
        )
        for line, module, name in _imported(tree)
        if module.split(".")[0] != PROJECT and not _permitted(module, name)
    )
    calls = (
        Finding(path, node.lineno, f"the core calls {node.func.id}, which does I/O")
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in IO_BUILTINS
    )
    return (*imports, *calls)


def main(_argv: list[str]) -> int:
    return report(found(core, (SOURCE,)), REMEDY)
