import ast
from collections.abc import Iterable, Iterator, Mapping
from types import MappingProxyType
from typing import cast, final, override

SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)
ATTRIBUTE_GETTERS = frozenset({"getattr", "builtins.getattr"})
CASTS = frozenset({"cast", "typing.cast"})
ANNOTATED = "Annotated"
LITERAL = "Literal"


def aliases(tree: ast.Module) -> Mapping[str, str]:
    found: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.update((alias.asname, alias.name) for alias in node.names if alias.asname)
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            found.update((alias.asname or alias.name, f"{node.module}.{alias.name}") for alias in node.names)
    return MappingProxyType(found)


def definitions(body: Iterable[ast.stmt]) -> Iterator[tuple[str, ast.stmt]]:
    for node in body:
        match node:
            case (
                ast.FunctionDef(name=name)
                | ast.AsyncFunctionDef(name=name)
                | ast.ClassDef(name=name)
                | ast.TypeAlias(name=ast.Name(id=name))
                | ast.AnnAssign(target=ast.Name(id=name))
            ):
                yield name, node
            case ast.Assign(targets=targets):
                yield from ((each.id, node) for each in targets if isinstance(each, ast.Name))
            case _:
                pass


def _own(scope: ast.AST) -> Iterator[ast.AST]:
    for child in ast.iter_child_nodes(scope):
        if not isinstance(child, SCOPES):
            yield child
            yield from _own(child)


type Scope = ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda


def _parameters(scope: Scope) -> Iterator[str]:
    return (each.arg for each in ast.walk(scope.args) if isinstance(each, ast.arg))


def _stored(node: Scope) -> frozenset[str]:
    names = (each.id for each in _own(node) if isinstance(each, ast.Name) and not isinstance(each.ctx, ast.Load))
    return frozenset((*names, *_parameters(node)))


@final
class _Resolved(ast.NodeTransformer):
    def __init__(self, names: Mapping[str, str]) -> None:
        self.names = names
        self.resolving: set[str] = set()

    def _scoped[S: (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)](self, node: S) -> S:
        outer, stored = self.names, _stored(node)
        self.names = {name: whole for name, whole in outer.items() if name not in stored}
        _ = self.generic_visit(node)
        self.names = outer
        return node

    @override
    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.FunctionDef:
        return self._scoped(node)

    @override
    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AsyncFunctionDef:
        return self._scoped(node)

    @override
    def visit_Lambda(self, node: ast.Lambda) -> ast.Lambda:
        return self._scoped(node)

    @override
    def visit_Name(self, node: ast.Name) -> ast.expr:
        dotted = self.names.get(node.id)
        if dotted is None or not isinstance(node.ctx, ast.Load) or node.id in self.resolving:
            return node
        self.resolving.add(node.id)
        resolved = cast("ast.expr", self.visit(ast.parse(dotted, mode="eval").body))
        self.resolving.discard(node.id)
        return ast.copy_location(resolved, node)

    @override
    def visit_Call(self, node: ast.Call) -> ast.expr:
        _ = self.generic_visit(node)
        match node:
            case ast.Call(args=[owner, ast.Constant(value=str(attribute))]) if (
                ast.unparse(node.func) in ATTRIBUTE_GETTERS and attribute.isidentifier()
            ):
                return ast.copy_location(ast.Attribute(owner, attribute, ast.Load()), node)
            case _:
                return node


def _last(node: ast.expr) -> str:
    return ast.unparse(node).rpartition(".")[2]


def _type_expression(node: ast.expr) -> ast.expr:
    match node:
        case ast.Constant(value=str(text)):
            return _type_expression(ast.parse(text, mode="eval").body)
        case ast.Subscript(value=value, slice=ast.Tuple(elts=[first, *_]) as metadata) if _last(value) == ANNOTATED:
            metadata.elts[0] = _type_expression(first)
        case ast.Subscript(value=value, slice=part) if _last(value) != LITERAL:
            node.value, node.slice = _type_expression(value), _type_expression(part)
        case ast.Tuple(elts=elements) | ast.List(elts=elements):
            node.elts = [_type_expression(each) for each in elements]
        case ast.BinOp(left=left, right=right):
            node.left, node.right = _type_expression(left), _type_expression(right)
        case _:
            pass
    return node


@final
class _Unquoted(ast.NodeTransformer):
    @override
    def visit_arg(self, node: ast.arg) -> ast.arg:
        if node.annotation is not None:
            node.annotation = _type_expression(node.annotation)
        return node

    def _returning[F: (ast.FunctionDef, ast.AsyncFunctionDef)](self, node: F) -> F:
        if node.returns is not None:
            node.returns = _type_expression(node.returns)
        _ = self.generic_visit(node)
        return node

    @override
    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.FunctionDef:
        return self._returning(node)

    @override
    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AsyncFunctionDef:
        return self._returning(node)

    @override
    def visit_AnnAssign(self, node: ast.AnnAssign) -> ast.AnnAssign:
        node.annotation = _type_expression(node.annotation)
        _ = self.generic_visit(node)
        return node

    @override
    def visit_Call(self, node: ast.Call) -> ast.Call:
        _ = self.generic_visit(node)
        if ast.unparse(node.func) in CASTS and node.args:
            node.args[0] = _type_expression(node.args[0])
        return node


# Both rewrite the tree they are given, which the checks parse for them alone: copying it cost most of their time.
def unquoted(tree: ast.Module) -> ast.Module:
    return ast.fix_missing_locations(cast("ast.Module", _Unquoted().visit(tree)))


def imports_resolved(tree: ast.Module) -> ast.Module:
    return ast.fix_missing_locations(cast("ast.Module", _Resolved(aliases(tree)).visit(tree)))
