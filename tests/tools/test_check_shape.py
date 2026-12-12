import pytest

from tools import check_shape
from tools.check_shape import MOST_LINES, MOST_METHODS, shape

IMPORTS = (
    "import collections\nimport hashlib\nimport queue\nimport re\nfrom pathlib import Path\n"
    "from types import MappingProxyType, SimpleNamespace\n\n"
)


def problems(path: str, source: str) -> list[str]:
    return [finding.problem for finding in shape(path, source)]


def test_a_module_may_have_up_to_the_most_lines() -> None:
    assert problems("src/ocrlayer/a.py", "x = 1\n" * MOST_LINES) == []
    assert problems("src/ocrlayer/a.py", "x = 1\n" * (MOST_LINES + 1)) == [
        f"module of 401 lines, more than {MOST_LINES}"
    ]


def test_a_class_may_have_up_to_the_most_methods() -> None:
    def source(n: int) -> str:
        return "class C:\n" + "".join(f"    def m{i}(self) -> None: ...\n" for i in range(n))

    assert problems("src/ocrlayer/a.py", source(MOST_METHODS)) == []
    assert problems("src/ocrlayer/a.py", source(MOST_METHODS + 1)) == ["class C has 11 methods, more than 10"]


def test_methods_written_otherwise_are_counted() -> None:
    plain = "".join(f"    def m{i}(self) -> None: ...\n" for i in range(MOST_METHODS - 4))
    others = (
        "    x = lambda self: 1\n    y = staticmethod(f)\n    w: object = functools.cached_property(g)\n"
        "    if A:\n        def z(self) -> None: ...\n    else:\n        v = classmethod(h)\n"
    )
    assert problems("src/ocrlayer/a.py", f"class C:\n{plain}{others}") == ["class C has 11 methods, more than 10"]
    nested = (
        "    def m(self) -> None:\n        def inner() -> None: ...\n\n    class Inner:\n        def n(self): ...\n"
    )
    assert problems("src/ocrlayer/a.py", f"class C:\n{plain}{nested}") == []


@pytest.mark.parametrize(
    "value",
    [
        "[]",
        "{}",
        "{1}",
        "[x for x in y]",
        "{x: 1 for x in y}",
        "{x for x in y}",
        "dict()",
        "collections.deque()",
        'str.maketrans("a", "b")',
        "SimpleNamespace()",
        "queue.Queue()",
        "f()",
        "A | {1}",
        "(1, [])",
        "builder.compile()",
        "f()[1:]",
        "[1, 2][:1]",
    ],
)
def test_a_mutable_module_value_is_found(value: str) -> None:
    assert problems("src/ocrlayer/a.py", f"{IMPORTS}X = {value}\n") == ["mutable value at module level"]
    assert problems("tools/a.py", f"{IMPORTS}X: object = {value}\n") == ["mutable value at module level"]


@pytest.mark.parametrize(
    "value",
    [
        "()",
        "frozenset({1})",
        "MappingProxyType({})",
        "re.compile('a')",
        "1",
        "-1 << 2",
        "(*A, 'b')",
        "range(3)",
        "A if B else 'c'",
        "f'{A}'",
        "A[1:]",
        "dict[str, int]",
        "(1, 2)[:1]",
        "hashlib.sha256(b'').hexdigest()",
        "Path('a')",
    ],
)
def test_an_immutable_module_value_passes(value: str) -> None:
    assert problems("src/ocrlayer/a.py", f"{IMPORTS}X = {value}\nY: int\n") == []


def test_module_values_under_a_condition_or_a_try_are_read() -> None:
    source = "if A:\n    X = []\ntry:\n    Y = {}\nexcept E:\n    Y = {}\nwith c:\n    Z = ()\n"
    assert problems("src/ocrlayer/a.py", source) == ["mutable value at module level"] * 3


def test_a_dataclass_imported_under_another_name_is_one() -> None:
    source = "from dataclasses import dataclass as dc\n\n\n@dc(frozen=True, slots=True)\nclass A:\n    x: int\n"
    assert problems("src/ocrlayer/domain/a.py", source) == []


def test_a_value_from_a_function_of_the_module_returning_an_immutable_type_passes() -> None:
    source = (
        "def f() -> tuple[int, ...]:\n    return ()\n\n\ndef g() -> list[int]:\n    return []\n\n\nX = f()\nY = g()\n"
    )
    assert problems("src/ocrlayer/a.py", source) == ["mutable value at module level"]


def test_values_inside_functions_and_in_tests_may_be_mutable() -> None:
    assert problems("src/ocrlayer/a.py", "def f() -> list[int]:\n    found = []\n    return found\n") == []
    assert problems("tests/a.py", "X = []\n") == []


def test_the_repository_has_its_shape() -> None:
    assert check_shape.main([]) == 0


def test_a_class_of_the_project_or_a_value_class_of_the_module_makes_a_module_value() -> None:
    imported = "from ocrlayer.core.settings import Settings\n\nX = Settings()\n"
    defined = "@dataclass(frozen=True, slots=True)\nclass C:\n    n: int\n\n\nX = C(1)\n"
    mutable = "class D:\n    n: int\n\n\nX = D()\n"
    assert (problems("src/ocrlayer/a.py", imported), problems("src/ocrlayer/a.py", defined)) == ([], [])
    assert problems("src/ocrlayer/a.py", mutable) == ["mutable value at module level"]
