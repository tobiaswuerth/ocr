import ast
import importlib
import inspect
from pathlib import Path

import pytest

TYPINGS = Path(__file__).resolve().parents[2] / "typings"
STUBS = sorted(TYPINGS.rglob("*.pyi"))
type Stubbed = dict[str, ast.ClassDef | ast.FunctionDef | ast.AnnAssign]


def _module(stub: Path) -> str:
    parts = stub.relative_to(TYPINGS).with_suffix("").parts
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def _public(body: list[ast.stmt]) -> Stubbed:
    named: Stubbed = {}
    for each in body:
        match each:
            case ast.ClassDef(name=name) | ast.FunctionDef(name=name) if not name.startswith("_") or name == "__init__":
                named[name] = each
            case ast.AnnAssign(target=ast.Name(id=name)) if not name.startswith("_"):
                named[name] = each
            case _:
                pass
    return named


def _plain(name: str) -> str:
    return name.replace("_", "").casefold()


def _mismatch(where: str, stub: ast.FunctionDef, runtime: object) -> list[str]:
    if not callable(runtime):
        return [f"{where} is no function"]
    try:
        parameters = list(inspect.signature(runtime).parameters.values())
    except ValueError:
        return []
    stated = [each.arg for each in [*stub.args.posonlyargs, *stub.args.args] if each.arg != "self"]
    positional = (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    actual = [each.name for each in parameters if each.kind in positional and each.name != "self"]
    keywords = {_plain(each.name) for each in parameters} | (
        {_plain(each.arg) for each in stub.args.kwonlyargs}
        if any(each.kind is inspect.Parameter.VAR_KEYWORD for each in parameters)
        else set[str]()
    )
    wrong = [name for name, real in zip(stated, actual, strict=False) if _plain(name) != _plain(real)]
    wrong += (
        stated[len(actual) :] if not any(each.kind is inspect.Parameter.VAR_POSITIONAL for each in parameters) else []
    )
    wrong += [each.arg for each in stub.args.kwonlyargs if _plain(each.arg) not in keywords]
    return [f"{where}({name})" for name in wrong]


def _missing(module: object, stubbed: Stubbed) -> list[str]:
    missing: list[str] = []
    for name, node in stubbed.items():
        owner: object = getattr(module, name, None)
        if owner is None:
            missing.append(name)
        elif isinstance(node, ast.FunctionDef):
            missing += _mismatch(name, node, owner)
        elif isinstance(node, ast.ClassDef):
            for method in (each for each in _public(node.body).values() if isinstance(each, ast.FunctionDef)):
                found: object = getattr(owner, method.name, None)
                if found is None:
                    missing.append(f"{name}.{method.name}")
                else:
                    missing += _mismatch(f"{name}.{method.name}", method, found)
    return missing


@pytest.mark.parametrize("stub", STUBS, ids=[_module(stub) for stub in STUBS])
def test_every_stubbed_name_exists_at_runtime_with_its_parameters(stub: Path) -> None:
    module = importlib.import_module(_module(stub))
    assert _missing(module, _public(ast.parse(stub.read_text(encoding="utf-8")).body)) == []
