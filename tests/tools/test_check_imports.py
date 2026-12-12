from tools.check_imports import declared, main, normalised, undeclared
from tools.findings import Finding

PROVIDERS = {"PIL": ["Pillow"], "yaml": ["PyYAML"], "tokenizers": ["tokenizers"]}


def test_names_are_compared_as_pypi_compares_them() -> None:
    assert normalised("Py_YAML.x") == "py-yaml-x"


def test_the_package_may_import_only_its_dependencies_and_tests_also_their_groups() -> None:
    pyproject = '[project]\ndependencies = ["pillow>=12", "PyYAML"]\n[dependency-groups]\ndev = ["tokenizers>=0.2"]\n'
    assert declared(pyproject) == (frozenset({"pillow", "pyyaml"}), frozenset({"pillow", "pyyaml", "tokenizers"}))


def test_imports_of_undeclared_or_unknown_distributions_are_named() -> None:
    files = {"a.py": "import os\nfrom PIL import Image\nimport tokenizers.models\nimport nowhere\nfrom . import b\n"}
    assert undeclared(files, PROVIDERS, frozenset({"pillow"})) == [
        Finding("a.py", 3, "imports tokenizers, of tokenizers, which pyproject.toml does not depend on"),
        Finding("a.py", 4, "imports nowhere, which no installed distribution provides"),
    ]


def test_own_modules_and_the_standard_library_need_no_declaration() -> None:
    files = {"a.py": "import ocrlayer.core\nfrom tests import fakes\nimport tools\nimport json\n"}
    assert undeclared(files, PROVIDERS, frozenset()) == []


def test_this_repository_declares_what_it_imports() -> None:
    assert main([]) == 0
