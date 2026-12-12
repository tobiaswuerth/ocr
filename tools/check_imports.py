import ast
import re
import sys
import tomllib
from collections.abc import Iterator, Mapping, Sequence
from importlib import metadata
from typing import cast

from tools.findings import Finding, read, report, sources

PACKAGE = ("src",)
DEVELOPMENT = ("tests", "tools", "noxfile.py")
OWN = frozenset({"ocrlayer", "tests", "tools", "__future__"})
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
REMEDY = (
    "Name the distribution in pyproject.toml: [project] dependencies for the package, which users get, and a "
    "dependency group for tests and tools."
)


def normalised(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _names(requirements: Sequence[str]) -> frozenset[str]:
    return frozenset(normalised(found.group()) for found in map(NAME.match, requirements) if found)


def declared(pyproject: str) -> tuple[frozenset[str], frozenset[str]]:
    parsed = tomllib.loads(pyproject)
    project = cast("dict[str, list[str]]", parsed.get("project", {}))
    groups = cast("dict[str, list[str]]", parsed.get("dependency-groups", {}))
    runtime = _names(project.get("dependencies", []))
    return runtime, runtime | _names([each for group in groups.values() for each in group])


def _imported(tree: ast.Module) -> Iterator[tuple[int, str]]:
    for node in ast.walk(tree):
        match node:
            case ast.Import(names=names):
                yield from ((node.lineno, alias.name.split(".")[0]) for alias in names)
            case ast.ImportFrom(module=str(module), level=0):
                yield node.lineno, module.split(".")[0]
            case _:
                pass


def _problem(module: str, providers: Mapping[str, Sequence[str]], depended: frozenset[str]) -> str | None:
    given = [normalised(each) for each in providers.get(module, ())]
    if not given:
        return f"imports {module}, which no installed distribution provides"
    if depended.isdisjoint(given):
        return f"imports {module}, of {', '.join(given)}, which pyproject.toml does not depend on"
    return None


def undeclared(
    files: Mapping[str, str], providers: Mapping[str, Sequence[str]], depended: frozenset[str]
) -> list[Finding]:
    return [
        Finding(path, line, problem)
        for path, text in files.items()
        for line, module in _imported(ast.parse(text))
        if module not in OWN and module not in sys.stdlib_module_names
        if (problem := _problem(module, providers, depended)) is not None
    ]


def main(_argv: list[str]) -> int:
    runtime, development = declared(read("pyproject.toml"))
    providers = metadata.packages_distributions()
    found = undeclared(sources(PACKAGE), providers, runtime) + undeclared(sources(DEVELOPMENT), providers, development)
    return report(found, REMEDY)
