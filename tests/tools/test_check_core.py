import pytest

from tools.check_core import CORE_MODULES, CORE_NAMES, core, main
from tools.findings import Finding

PATH = "src/ocrlayer/core/a.py"


def problems(source: str) -> list[str]:
    return [finding.problem for finding in core(PATH, source)]


@pytest.mark.parametrize(
    "source",
    [
        "import re\nimport math\nimport unicodedata\nimport textwrap\nimport html\n",
        "from dataclasses import dataclass, field\nfrom enum import StrEnum\nfrom typing import final, override\n",
        "from collections.abc import Hashable, Sequence\nimport collections.abc\n",
        "from pathlib import PurePath\nfrom html.parser import HTMLParser\nfrom html import escape\n",
        "from __future__ import annotations\nfrom ocrlayer.core.blocks import Box\n",
        "from . import pages\nfrom .x import y\n",
        "def f(a: int) -> int:\n    return abs(a)\n",
    ],
)
def test_what_the_core_may_import_and_call_passes(source: str) -> None:
    assert problems(source) == []


@pytest.mark.parametrize(
    "source",
    [
        "import urllib.request\n",
        "import sqlite3\n",
        "import threading\n",
        "import logging\n",
        "import time\n",
        "import os, io\n",
        "import os.path\n",
        "from time import sleep\n",
        "from os import path\n",
        "import importlib\n",
        "from pathlib import Path\n",
        "from pathlib import PurePath, Path\n",
        "import pathlib\n",
        "import html.parser\n",
        "from html import parser\n",
        "from re import *\nfrom pathlib import *\n",
        "import torch\n",
        "from PIL import Image\n",
    ],
)
def test_any_other_module_or_name_is_refused(source: str) -> None:
    assert problems(source) != []


def test_every_import_is_named_with_its_line_and_what_to_do() -> None:
    found = core(PATH, "import re\nimport time\nfrom pathlib import PurePath, Path\n")
    assert found == (
        Finding(PATH, 2, "the core imports time, which is not on the core's allowlist"),
        Finding(PATH, 3, "the core imports pathlib.Path, which is not on the core's allowlist"),
    )


def test_a_module_imported_inside_a_function_or_a_type_checking_block_counts() -> None:
    source = "def f() -> None:\n    import socket\n\n\nif TYPE_CHECKING:\n    from pathlib import Path\n"
    assert len(problems(source)) == 2


@pytest.mark.parametrize("name", ["open", "print", "input", "exec", "eval", "compile", "__import__", "breakpoint"])
def test_a_builtin_that_does_io_is_refused(name: str) -> None:
    assert problems(f"x = {name}('a')\n") == [f"the core calls {name}, which does I/O"]


def test_a_name_that_only_looks_like_a_builtin_passes() -> None:
    assert problems("def f(printer: int, o) -> int:\n    return o.open(printer)\n") == []


def test_the_tables_hold_no_overlap() -> None:
    assert not CORE_MODULES & CORE_NAMES.keys()


def test_the_core_of_this_repository_passes() -> None:
    assert main([]) == 0
