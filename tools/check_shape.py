import ast
from collections.abc import Iterator
from functools import partial

from tools.findings import PYTHON_ROOTS, Finding, found, report, sources
from tools.immutables import NO_PROJECT, Project, last_name, mutable_module_values, parsed, project_of, statements

MOST_LINES = 400
MOST_METHODS = 10
PROJECT_ROOTS = ("src/ocrlayer", "tools")
METHOD_MAKERS = frozenset({"staticmethod", "classmethod", "property", "cached_property", "partialmethod"})
REMEDY = (
    "Split what grew too large by responsibility. Hold module values in immutable types (tuple, frozenset, "
    "MappingProxyType), or make them in a function whose return type is one."
)


def too_long(path: str, source: str) -> Iterator[Finding]:
    lines = source.count("\n")
    if lines > MOST_LINES:
        yield Finding(path, 1, f"module of {lines} lines, more than {MOST_LINES}")


def _is_method(node: ast.stmt) -> bool:
    match node:
        case ast.FunctionDef() | ast.AsyncFunctionDef():
            return True
        case ast.Assign(value=value) | ast.AnnAssign(value=ast.expr() as value):
            return isinstance(value, ast.Lambda) or (
                isinstance(value, ast.Call) and last_name(value.func) in METHOD_MAKERS
            )
        case _:
            return False


def too_many_methods(path: str, tree: ast.Module) -> Iterator[Finding]:
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            methods = sum(map(_is_method, statements(node)))
            if methods > MOST_METHODS:
                yield Finding(path, node.lineno, f"class {node.name} has {methods} methods, more than {MOST_METHODS}")


def shape(path: str, source: str, project: Project = NO_PROJECT) -> tuple[Finding, ...]:
    tree = parsed(source)
    return (
        *too_long(path, source),
        *too_many_methods(path, tree),
        *(() if path.startswith("tests/") else mutable_module_values(path, tree, project)),
    )


def main(_argv: list[str]) -> int:
    project = project_of(sources(PROJECT_ROOTS))
    return report(found(partial(shape, project=project), PYTHON_ROOTS), REMEDY)
