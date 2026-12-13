from collections.abc import Mapping

import pytest

from tools import check_shape
from tools.check_shape import MOST_LINES, MOST_METHODS, shape
from tools.immutables import project_of

IMPORTS = (
    "import collections\nimport hashlib\nimport queue\nimport re\nfrom pathlib import Path\n"
    "from types import MappingProxyType, SimpleNamespace\n\n"
)


def problems(path: str, source: str, project: Mapping[str, str] | None = None) -> list[str]:
    return [finding.problem for finding in shape(path, source, project_of(project or {}))]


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


CLASSES = {
    "src/ocrlayer/core/kinds.py": (
        "import enum\nimport typing\nfrom dataclasses import dataclass\n\n\n"
        "@dataclass(frozen=True, slots=True)\nclass Frozen:\n    n: int = 0\n\n\n"
        "class Colour(enum.Enum):\n    RED = 1\n\n\nclass Pair(typing.NamedTuple):\n    a: int\n\n\n"
        "class Open:\n    items: list[int]\n\n\nclass Loose:\n    n: int = 0\n"
    ),
    "src/ocrlayer/core/__init__.py": "LIMIT = 3\nCACHE = []\n",
}
MUTABLE = ["mutable value at module level"]


@pytest.mark.parametrize("name", ["Frozen", "Pair", "Colour"])
def test_a_project_class_that_is_immutable_makes_a_module_value(name: str) -> None:
    assert problems("src/ocrlayer/a.py", f"from ocrlayer.core.kinds import {name}\n\nX = {name}()\n", CLASSES) == []
    assert (
        problems("src/ocrlayer/a.py", f"import ocrlayer.core.kinds\n\nX = ocrlayer.core.kinds.{name}()\n", CLASSES)
        == []
    )


@pytest.mark.parametrize("name", ["Open", "Loose"])
def test_a_project_class_that_is_mutable_makes_a_mutable_module_value(name: str) -> None:
    source = f"from ocrlayer.core.kinds import {name}\n\nX = {name}()\n"
    assert problems("src/ocrlayer/a.py", source, CLASSES) == MUTABLE


def test_a_capitalised_name_the_project_does_not_define_is_no_immutable_class() -> None:
    assert problems("src/ocrlayer/a.py", "from ocrlayer.core.queues import Queue\n\nCACHE = Queue()\n") == MUTABLE
    assert problems("src/ocrlayer/a.py", "from ocrlayer.core.kinds import Gone\n\nX = Gone()\n", CLASSES) == MUTABLE


def test_a_class_of_the_module_makes_a_module_value_when_it_is_a_value_class_alone() -> None:
    defined = "@dataclass(frozen=True, slots=True)\nclass C:\n    n: int\n\n\nX = C(1)\n"
    mutable = "class D:\n    n: int\n\n\nX = D()\n"
    assert problems("src/ocrlayer/a.py", defined) == []
    assert problems("src/ocrlayer/a.py", mutable) == MUTABLE


def test_a_name_has_the_mutability_of_the_module_value_it_names() -> None:
    assert problems("src/ocrlayer/a.py", "CACHE = []\nALIAS = CACHE\nMORE = ALIAS\nSLICE = CACHE[1:]\n") == MUTABLE * 4
    assert problems("src/ocrlayer/a.py", "ONE = (1,)\nTWO = ONE\nTHREE = (*TWO, 3)\nif X:\n    FOUR = TWO\n") == []
    assert problems("src/ocrlayer/a.py", "A = B\nB = A\nC = ()\n") == []
    assert problems("src/ocrlayer/a.py", "X = ()\nX = []\nY = X\n") == MUTABLE * 2


def test_a_name_that_is_a_function_class_or_builtin_is_no_mutable_value() -> None:
    assert (
        problems("src/ocrlayer/a.py", "def f() -> None: ...\n\n\nclass C: ...\n\n\nX = (f, C, int, __name__)\n") == []
    )


def test_an_attribute_of_an_imported_module_is_mutable_unless_it_is_known_to_be_immutable() -> None:
    assert problems("src/ocrlayer/a.py", "import os\n\nENV = os.environ\n") == MUTABLE
    assert problems("src/ocrlayer/a.py", "from os import environ\n\nENV = environ\n") == MUTABLE
    assert problems("src/ocrlayer/a.py", "import os as o\n\nENV = o.environ\n") == MUTABLE
    assert problems("src/ocrlayer/a.py", "import sys\n\nPATH = sys.path\nSIZE = sys.maxsize\n") == MUTABLE * 2
    assert problems("src/ocrlayer/a.py", "import sys\nimport os.path\n\nV = sys.version_info\nP = sys.platform\n") == []


def test_a_class_of_an_imported_module_is_no_mutable_value() -> None:
    assert problems("src/ocrlayer/a.py", "import ast\n\nSCOPES = (ast.FunctionDef, ast.Name)\nKIND = ast.Name\n") == []


def test_an_attribute_of_the_project_is_what_the_project_defines() -> None:
    defined = "from ocrlayer import core\nimport ocrlayer.core.kinds as kinds\n\nA = core.LIMIT\nB = kinds.Colour.RED\n"
    assert problems("src/ocrlayer/a.py", defined, CLASSES) == []
    assert problems("src/ocrlayer/a.py", "from ocrlayer import core\n\nB = core.NOTHING\n", CLASSES) == MUTABLE


def test_an_attribute_of_a_local_value_class_is_immutable_and_of_another_class_mutable() -> None:
    source = (
        "class Colour(Enum):\n    RED = 1\n\n\nclass Open:\n    items = []\n\n\n"
        "A = Colour.RED\nB = Open.items\nC = Colour\n"
    )
    assert problems("src/ocrlayer/a.py", source) == MUTABLE


def test_an_attribute_of_a_module_value_has_the_mutability_of_that_value() -> None:
    source = (
        "import re\n\nBASE = re.compile('a')\nA = BASE.pattern\nLIST = []\nB = LIST.copy\nC = f().x\nD = (1,).real\n"
    )
    assert problems("src/ocrlayer/a.py", source) == MUTABLE * 3
