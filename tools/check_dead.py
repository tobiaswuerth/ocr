import ast
import re
import tomllib
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import PurePosixPath
from types import MappingProxyType
from typing import cast

from tools.canonical import aliases, definitions, imports_resolved, unquoted
from tools.findings import Finding, read, report, sources

SOURCE = "src/ocrlayer"
DOTTED = re.compile(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+")
SCRIPT = "__main__"
OVERRIDE = "override"
PROTOCOLS = frozenset({"typing.Protocol", "typing_extensions.Protocol"})
REMEDY = "Delete what nothing uses, or use it: a test alone keeps no code alive."


def module_of(path: str) -> str:
    parts = PurePosixPath(path).with_suffix("").parts[1:]
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


@dataclass(frozen=True, slots=True)
class _Module:
    path: str
    name: str
    tree: ast.Module


@dataclass(frozen=True, slots=True)
class _Known:
    modules: frozenset[str]
    classes: frozenset[str]
    protocols: Mapping[str, frozenset[str]]


@dataclass(frozen=True, slots=True)
class _Edge:
    node: str
    references: list[str]
    uses: frozenset[str]


@dataclass(frozen=True, slots=True)
class _Member:
    """A method or a class-level attribute of a class of the package."""

    path: str
    node: str
    owner: str
    line: int
    kept: bool


def _qualified(module: str, node: ast.expr) -> str:
    match node:
        case ast.Name(id=name):
            return f"{module}.{name}"
        case ast.Subscript(value=value):
            return _qualified(module, value)
        case _:
            return ast.unparse(node)


def _protocols(modules: Iterable[_Module]) -> Mapping[str, frozenset[str]]:
    classes = {
        f"{module.name}.{node.name}": (module.name, node)
        for module in modules
        for node in module.tree.body
        if isinstance(node, ast.ClassDef) and any(_qualified(module.name, base) in PROTOCOLS for base in node.bases)
    }

    def members(protocol: str) -> frozenset[str]:
        module, node = classes[protocol]
        bases = (_qualified(module, base) for base in node.bases)
        own = frozenset(name for name, _ in definitions(node.body))
        return own.union(*(members(base) for base in bases if base in classes))

    return MappingProxyType({protocol: members(protocol) for protocol in classes})


def _references(module: str, node: ast.AST, known: _Known) -> Iterator[str]:
    for each in ast.walk(node):
        match each:
            case ast.ImportFrom(module=str(source), names=names, level=0):
                yield source
                yield from (whole for alias in names if (whole := f"{source}.{alias.name}") in known.modules)
            case ast.Import(names=names):
                yield from (alias.name for alias in names)
            case ast.AnnAssign(annotation=annotation, value=ast.expr() as value) if (
                protocol := _qualified(module, annotation)
            ) in known.protocols:
                yield from (f"{ast.unparse(value)}.{member}" for member in known.protocols[protocol])
            case ast.Attribute():
                yield ast.unparse(each)
            case ast.Name(id=name, ctx=ast.Load()):
                yield f"{module}.{name}"
            # A definition named by its dotted path, as importlib.import_module and entry points name one.
            case ast.Constant(value=str(text)) if DOTTED.fullmatch(text):
                yield text
            case _:
                pass


def _uses(node: ast.AST) -> Iterator[str]:
    """The names that code gives to what it uses without naming the definition: attributes, keywords, strings."""
    for each in ast.walk(node):
        match each:
            case ast.Attribute(attr=name) | ast.keyword(arg=str(name)) | ast.Constant(value=str(name)):
                yield name
            case ast.MatchClass(kwd_attrs=names):
                yield from names
            case _:
                pass


def _edge(node: str, module: str, parts: Iterable[ast.AST], known: _Known) -> _Edge:
    held = list(parts)
    references = [each for part in held for each in _references(module, part, known)]
    return _Edge(node, references, frozenset(name for part in held for name in _uses(part)))


def _class_edges(module: _Module, node: ast.ClassDef, known: _Known) -> Iterator[_Edge]:
    owner = f"{module.name}.{node.name}"
    members = list(definitions(node.body))
    held = {id(statement) for _, statement in members}
    own = [statement for statement in node.body if id(statement) not in held]
    class_edge = _edge(owner, module.name, [*node.decorator_list, *node.bases, *node.keywords, *own], known)
    yield _Edge(owner, [module.name, *class_edge.references], class_edge.uses)
    for name, statement in members:
        member = _edge(f"{owner}.{name}", module.name, [statement], known)
        yield _Edge(member.node, [owner, *member.references], member.uses)


def _edges(module: _Module, known: _Known) -> Iterator[_Edge]:
    defined = list(definitions(module.tree.body))
    held = {id(node) for _, node in defined}
    statements = [node for node in module.tree.body if id(node) not in held]
    parent = module.name.rpartition(".")[0]
    top = _edge(module.name, module.name, statements, known)
    yield _Edge(module.name, [parent, *top.references], top.uses)
    for name, node in defined:
        if isinstance(node, ast.ClassDef):
            yield from _class_edges(module, node, known)
        else:
            plain = _edge(f"{module.name}.{name}", module.name, [node], known)
            yield _Edge(plain.node, [module.name, *plain.references], plain.uses)
    for alias, target in aliases(module.tree).items():
        yield _Edge(f"{module.name}.{alias}", [target], frozenset())


def _overrides_outside(module: _Module, node: ast.ClassDef, statement: ast.stmt, known: _Known) -> bool:
    """A method marked @override of a base the package does not define is called by that base's library."""
    if not isinstance(statement, ast.FunctionDef | ast.AsyncFunctionDef):
        return False
    marked = any(ast.unparse(decorator).endswith(OVERRIDE) for decorator in statement.decorator_list)
    return marked and any(_qualified(module.name, base) not in known.classes for base in node.bases)


def _members(module: _Module, known: _Known) -> Iterator[_Member]:
    for node in module.tree.body:
        if isinstance(node, ast.ClassDef):
            owner = f"{module.name}.{node.name}"
            for name, statement in definitions(node.body):
                kept = _kept(name) or owner in known.protocols or _overrides_outside(module, node, statement, known)
                yield _Member(module.path, f"{owner}.{name}", owner, statement.lineno, kept)


def _target(reference: str, nodes: Mapping[str, object]) -> str | None:
    parts = reference.split(".")
    return next(
        (whole for end in range(len(parts), 0, -1) if (whole := ".".join(parts[:end])) in nodes),
        None,
    )


def _walk(edges: Mapping[str, list[str]], roots: Iterable[str]) -> set[str]:
    reached: set[str] = set()
    waiting = [found for root in roots if (found := _target(root, edges)) is not None]
    while waiting:
        node = waiting.pop()
        if node not in reached:
            reached.add(node)
            waiting += [found for each in edges[node] if (found := _target(each, edges)) is not None]
    return reached


def _reached(
    edges: Mapping[str, list[str]], uses: Mapping[str, frozenset[str]], members: Iterable[_Member], roots: list[str]
) -> set[str]:
    """What the entry points reach; a member of a reached class is reached once reached code uses its name."""
    held = list(members)
    woken: set[str] = set()
    while True:
        reached = _walk(edges, [*roots, *woken])
        used = frozenset[str]().union(*(uses[node] for node in reached))
        wanted = {
            member.node for member in held if member.owner in reached and (member.kept or _name(member.node) in used)
        }
        if wanted <= woken:
            return reached
        woken |= wanted


def _name(node: str) -> str:
    return node.rpartition(".")[2]


def _kept(name: str) -> bool:
    return name.startswith("__") and name.endswith("__")


def entry_points(pyproject: str) -> frozenset[str]:
    project = cast("dict[str, dict[str, str]]", tomllib.loads(pyproject).get("project", {}))
    scripts = [*project.get("scripts", {}).values(), *project.get("gui-scripts", {}).values()]
    return frozenset(target.replace(":", ".") for target in scripts)


def dead(texts: Mapping[str, str], kept: frozenset[str]) -> tuple[Finding, ...]:
    modules = [
        _Module(path, module_of(path), imports_resolved(unquoted(ast.parse(text)))) for path, text in texts.items()
    ]
    classes = frozenset(f"{m.name}.{n.name}" for m in modules for n in m.tree.body if isinstance(n, ast.ClassDef))
    known = _Known(frozenset(module.name for module in modules), classes, _protocols(modules))
    edges: dict[str, list[str]] = {}
    uses: dict[str, frozenset[str]] = {}
    for module in modules:
        for edge in _edges(module, known):
            edges.setdefault(edge.node, []).extend(edge.references)
            uses[edge.node] = uses.get(edge.node, frozenset()) | edge.uses
    members: dict[str, _Member] = {}
    for module in modules:
        for member in _members(module, known):
            _ = members.setdefault(member.node, member)
    scripts = (module.name for module in modules if module.name.rpartition(".")[2] == SCRIPT)
    reached = _reached(edges, uses, members.values(), [*kept, *scripts])
    return (
        *(
            Finding(module.path, node.lineno, f"{name} is reached from no entry point or script")
            for module in modules
            for name, node in definitions(module.tree.body)
            if not _kept(name) and f"{module.name}.{name}" not in reached
        ),
        *(
            Finding(member.path, member.line, f"{_dotted(member)} is reached from no entry point or script")
            for member in members.values()
            if member.owner in reached and member.node not in reached
        ),
    )


def _dotted(member: _Member) -> str:
    return f"{_name(member.owner)}.{_name(member.node)}"


def main(_argv: list[str]) -> int:
    kept = entry_points(read("pyproject.toml"))
    return report(dead(sources((SOURCE,)), kept), REMEDY)
