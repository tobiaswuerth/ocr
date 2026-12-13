import ast
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from types import MappingProxyType

from tools.canonical import definitions, imports_resolved, unquoted
from tools.findings import Finding

VALUE_BASES = frozenset({"NamedTuple", "Enum", "StrEnum", "IntEnum", "Flag", "IntFlag", "Protocol"})
ERROR_SUFFIXES = ("Error", "Exception")
IMMUTABLE_TYPES = frozenset(
    {"frozenset", "tuple", "MappingProxyType", "str", "int", "float", "bytes", "bool", "range", "Path", "PurePosixPath"}
)
IMMUTABLE_CALLS = frozenset(
    {
        *("frozenset", "tuple", "str", "int", "float", "bytes", "bool", "range"),
        *("types.MappingProxyType", "pathlib.Path", "pathlib.PurePosixPath", "re.compile", "struct.Struct"),
        *("typing.NewType", "typing.TypeVar", "importlib.metadata.version"),
    }
)
IMMUTABLE_METHODS = frozenset({"hexdigest", "resolve"})
# Attributes of imported modules that hold an immutable value. A class (ast.FunctionDef, a CamelCase name) is one too;
# any other attribute of an imported module may be a mutable one (os.environ, sys.path) and is refused.
IMMUTABLE_ATTRIBUTES = frozenset({"sys.platform", "sys.version_info"})


def statements(node: ast.AST) -> Iterator[ast.stmt]:
    for child in ast.iter_child_nodes(node):
        if isinstance(child, ast.stmt):
            yield child
            if not isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
                yield from statements(child)
        elif isinstance(child, ast.excepthandler | ast.match_case):
            yield from statements(child)


def last_name(node: ast.expr) -> str:
    match node:
        case ast.Name(id=name) | ast.Attribute(attr=name):
            return name
        case ast.Subscript(value=inner):
            return last_name(inner)
        case _:
            return ""


def parsed(source: str) -> ast.Module:
    return imports_resolved(unquoted(ast.parse(source)))


def _is_true(node: ast.expr | None) -> bool:
    return isinstance(node, ast.Constant) and node.value is True


def _is_frozen_slotted_dataclass(node: ast.ClassDef) -> bool:
    for decorator in node.decorator_list:
        if isinstance(decorator, ast.Call) and last_name(decorator.func) == "dataclass":
            options = {keyword.arg: keyword.value for keyword in decorator.keywords}
            if _is_true(options.get("frozen")) and _is_true(options.get("slots")):
                return True
    return False


def _is_value_base(base: ast.expr) -> bool:
    name = last_name(base)
    return name in VALUE_BASES or name.endswith(ERROR_SUFFIXES)


def is_value_class(node: ast.ClassDef) -> bool:
    return _is_frozen_slotted_dataclass(node) or any(map(_is_value_base, node.bases))


def module_name(path: str) -> str:
    parts = path.removeprefix("src/").removesuffix(".py").split("/")
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


@dataclass(frozen=True, slots=True)
class Project:
    """What the modules of the project define: every name, and which of its classes hold immutable values."""

    defined: frozenset[str]
    value_classes: frozenset[str]


NO_PROJECT = Project(frozenset(), frozenset())


def project_of(texts: Mapping[str, str]) -> Project:
    names: set[str] = set()
    classes: set[str] = set()
    for path, text in texts.items():
        module, tree = module_name(path), parsed(text)
        names.add(module)
        for name, node in definitions(statements(tree)):
            names.add(f"{module}.{name}")
            if isinstance(node, ast.ClassDef) and is_value_class(node):
                classes.add(f"{module}.{name}")
    return Project(frozenset(names), frozenset(classes))


@dataclass(frozen=True, slots=True)
class _Module:
    assigned: Mapping[str, tuple[ast.expr, ...]]
    value_classes: frozenset[str]
    mutable_classes: frozenset[str]
    returning: frozenset[str]
    imported: frozenset[str]
    project: Project


def _assigned(tree: ast.Module) -> Mapping[str, tuple[ast.expr, ...]]:
    found: dict[str, list[ast.expr]] = {}
    for node in statements(tree):
        match node:
            case ast.Assign(targets=targets, value=value):
                for target in targets:
                    if isinstance(target, ast.Name):
                        found.setdefault(target.id, []).append(value)
            case ast.AnnAssign(target=ast.Name(id=name), value=ast.expr() as value):
                found.setdefault(name, []).append(value)
            case _:
                pass
    return MappingProxyType({name: tuple(values) for name, values in found.items()})


def _imported(tree: ast.Module) -> frozenset[str]:
    roots: set[str] = set()
    for node in ast.walk(tree):
        match node:
            case ast.Import(names=names):
                roots.update(alias.name.split(".")[0] for alias in names)
            case ast.ImportFrom(module=str(module), level=0):
                roots.add(module.split(".")[0])
            case _:
                pass
    return frozenset(roots)


def _module_of(tree: ast.Module, project: Project) -> _Module:
    nodes = list(statements(tree))
    classes = [node for node in nodes if isinstance(node, ast.ClassDef)]
    returning = (
        node.name
        for node in nodes
        if isinstance(node, ast.FunctionDef) and node.returns is not None and last_name(node.returns) in IMMUTABLE_TYPES
    )
    return _Module(
        assigned=_assigned(tree),
        value_classes=frozenset(node.name for node in classes if is_value_class(node)),
        mutable_classes=frozenset(node.name for node in classes if not is_value_class(node)),
        returning=frozenset(returning),
        imported=_imported(tree),
        project=project,
    )


def _made_immutable(call: ast.Call, module: _Module) -> bool:
    called = ast.unparse(call.func)
    method = isinstance(call.func, ast.Attribute) and call.func.attr in IMMUTABLE_METHODS
    trusted = called in module.value_classes or called in module.returning or called in module.project.value_classes
    return called in IMMUTABLE_CALLS or trusted or method


def _root(node: ast.expr) -> str:
    while isinstance(node, ast.Attribute):
        node = node.value
    return node.id if isinstance(node, ast.Name) else ""


def _is_class_name(name: str) -> bool:
    return name[:1].isupper() and not name.isupper()


def _attribute_immutable(node: ast.Attribute, module: _Module, seen: frozenset[str]) -> bool:
    owner = ast.unparse(node.value)
    if ast.unparse(node) in module.project.defined | IMMUTABLE_ATTRIBUTES or _is_class_name(node.attr):
        return True
    if owner in module.value_classes | module.project.value_classes:
        return True
    if owner in module.mutable_classes or _root(node) in module.imported:
        return False
    return _immutable(node.value, module, seen)


def _name_immutable(name: str, module: _Module, seen: frozenset[str]) -> bool:
    if name in seen:
        return True
    return all(_immutable(value, module, seen | {name}) for value in module.assigned.get(name, ()))


def _operands(value: ast.expr) -> tuple[ast.expr, ...] | None:
    match value:
        case ast.Tuple(elts=items):
            return tuple(items)
        case ast.Starred(value=inner) | ast.UnaryOp(operand=inner) | ast.Subscript(value=inner):
            return (inner,)
        case ast.BinOp(left=left, right=right) | ast.IfExp(body=left, orelse=right):
            return left, right
        case _:
            return None


def _immutable(value: ast.expr, module: _Module, seen: frozenset[str]) -> bool:
    match value:
        case ast.Constant() | ast.Lambda() | ast.JoinedStr():
            return True
        case ast.Name(id=name):
            return _name_immutable(name, module, seen)
        case ast.Attribute():
            return _attribute_immutable(value, module, seen)
        case ast.Call():
            return _made_immutable(value, module)
        case _:
            operands = _operands(value)
            return operands is not None and all(_immutable(each, module, seen) for each in operands)


def mutable_module_values(path: str, tree: ast.Module, project: Project) -> Iterator[Finding]:
    module = _module_of(tree, project)
    for node in statements(tree):
        value = node.value if isinstance(node, ast.Assign | ast.AnnAssign) else None
        if value is not None and not _immutable(value, module, frozenset()):
            yield Finding(path, node.lineno, "mutable value at module level")
