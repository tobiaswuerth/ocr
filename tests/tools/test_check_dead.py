from tools import check_dead
from tools.check_dead import dead, entry_points, module_of

NOTHING_KEPT: frozenset[str] = frozenset()


def unused(sources: dict[str, str], kept: frozenset[str] = NOTHING_KEPT) -> list[str]:
    return [finding.problem.split(" ", 1)[0] for finding in dead(sources, kept)]


def places(sources: dict[str, str], kept: frozenset[str] = NOTHING_KEPT) -> list[str]:
    return [finding.path for finding in dead(sources, kept)]


def test_a_module_is_named_by_its_path() -> None:
    assert (module_of("src/ocrlayer/app/search.py"), module_of("src/ocrlayer/app/__init__.py")) == (
        "ocrlayer.app.search",
        "ocrlayer.app",
    )


def test_a_name_nothing_imports_or_reads_is_found() -> None:
    sources = {
        "src/ocrlayer/__main__.py": "import ocrlayer.b\n",
        "src/ocrlayer/a.py": (
            "def used() -> int:\n    return HELD\n\n\ndef unused() -> None: ...\n\n\nHELD = 1\nREAD = HELD\n"
        ),
        "src/ocrlayer/b.py": "from ocrlayer.a import used\n\nused()\n",
    }
    assert unused(sources) == ["unused", "READ"]


def test_a_name_read_through_a_module_alias_is_used() -> None:
    sources = {
        "src/ocrlayer/__main__.py": "import ocrlayer.b\n",
        "src/ocrlayer/a.py": "X = 1\n",
        "src/ocrlayer/b.py": "import ocrlayer.a as held\n\nprint(held.X)\n",
    }
    assert unused(sources) == []


def test_a_name_of_another_module_with_the_same_name_keeps_nothing_alive() -> None:
    sources = {
        "src/ocrlayer/__main__.py": "import ocrlayer.a\nimport ocrlayer.b\n",
        "src/ocrlayer/a.py": "def search() -> None: ...\n",
        "src/ocrlayer/b.py": "def search() -> None: ...\n\n\nsearch()\n",
    }
    assert places(sources) == ["src/ocrlayer/a.py"]


def test_entry_points_and_the_script_are_the_only_roots_and_no_package_is_alive_by_its_name() -> None:
    sources = {
        "src/ocrlayer/c.py": (
            "def main() -> None:\n    _own()\n\n\ndef _own() -> None: ...\n\n\n"
            "def helper() -> None: ...\n\n\ndef scripted() -> None: ...\n"
        ),
        "src/ocrlayer/api/s.py": "import ocrlayer.c\n\n\ndef offered() -> None:\n    ocrlayer.c.helper()\n",
        "src/ocrlayer/__main__.py": "from ocrlayer.c import scripted\n\nscripted()\n",
    }
    assert unused(sources, frozenset({"ocrlayer.c.main"})) == ["helper", "offered"]


def test_a_protocol_member_keeps_alive_only_the_module_loaded_through_it() -> None:
    loader = (
        'from typing import TYPE_CHECKING, Protocol\n\nfrom ocrlayer.late import late\n\nLOADED = "ocrlayer.q"\n\n\n'
        "class Loaded(Protocol):\n    def run(self) -> None: ...\n\n\n"
        "def main() -> None:\n    late(LOADED, Loaded).run()\n\n\n"
        "if TYPE_CHECKING:\n    from ocrlayer import q as _q\n\n    _Q: Loaded = _q\n"
    )
    sources = {
        "src/ocrlayer/p.py": loader,
        "src/ocrlayer/q.py": "def run() -> None: ...\n",
        "src/ocrlayer/r.py": "def run() -> None: ...\n",
    }
    assert places(sources, frozenset({"ocrlayer.p.main"})) == ["src/ocrlayer/r.py"]


def test_a_protocol_holds_the_members_of_the_protocols_it_extends() -> None:
    loader = (
        "from typing import TYPE_CHECKING, Protocol\n\n\n"
        "class Closing(Protocol):\n    def close(self) -> None: ...\n\n\n"
        "class Loaded(Closing, Protocol):\n    NAME: str\n\n\n"
        "if TYPE_CHECKING:\n    import ocrlayer.q\n\n    _Q: Loaded = ocrlayer.q\n"
    )
    sources = {
        "src/ocrlayer/__main__.py": "import ocrlayer.p\n",
        "src/ocrlayer/p.py": loader,
        "src/ocrlayer/q.py": 'NAME = "q"\n\n\ndef close() -> None: ...\n\n\ndef opened() -> None: ...\n',
    }
    assert unused(sources) == ["opened"]


def test_a_class_named_like_a_protocol_is_none() -> None:
    sources = {
        "src/ocrlayer/__main__.py": "import ocrlayer.p\n",
        "src/ocrlayer/p.py": (
            "import ocrlayer.q\nfrom h11 import Protocol as H11Protocol\n\n\n"
            "class Heads(H11Protocol):\n    def run(self) -> None: ...\n\n\n"
            "_Q: Heads = ocrlayer.q\nprint(_Q)\n"
        ),
        "src/ocrlayer/q.py": "def run() -> None: ...\n",
    }
    assert unused(sources) == ["run"]


def test_functions_that_only_call_each_other_are_dead() -> None:
    sources = {
        "src/ocrlayer/__main__.py": "import ocrlayer.a\n",
        "src/ocrlayer/a.py": (
            "def ping() -> None:\n    pong()\n\n\ndef pong() -> None:\n    ping()\n\n\n"
            "def again() -> None:\n    again()\n"
        ),
    }
    assert unused(sources) == ["ping", "pong", "again"]


def test_an_unused_private_module_value_is_dead() -> None:
    sources = {
        "src/ocrlayer/__main__.py": "import ocrlayer.a\n",
        "src/ocrlayer/a.py": '__all__ = ["WHY"]\n_WHY = "because"\n_READ = 1\nprint(_READ)\n',
    }
    assert unused(sources) == ["_WHY"]


def test_a_module_s_own_statements_run_only_when_something_imports_it() -> None:
    module = "def started() -> None: ...\n\n\nstarted()\n"
    assert unused({"src/ocrlayer/a.py": module}) == ["started"]
    assert unused({"src/ocrlayer/a.py": module, "src/ocrlayer/__main__.py": "import ocrlayer.a\n"}) == []


def test_a_name_imported_for_type_checking_alone_is_used() -> None:
    sources = {
        "src/ocrlayer/__main__.py": "import ocrlayer.b\n",
        "src/ocrlayer/a.py": "class Shape: ...\n",
        "src/ocrlayer/b.py": (
            "from typing import TYPE_CHECKING\n\nif TYPE_CHECKING:\n    from ocrlayer.a import Shape\n\n\n"
            'def drawn(shape: "Shape") -> None: ...\n\n\ndrawn(None)\n'
        ),
    }
    assert unused(sources) == []


def test_a_name_in_a_quoted_annotation_or_cast_is_used() -> None:
    module = (
        "from typing import Annotated, Literal, cast\n\n\nclass _Kind: ...\n\n\nclass _Other: ...\n\n\n"
        'def made(kind: "list[_Kind]", tag: Literal["a b"], said: Annotated[int, "a b c"]) -> "_Other | None":\n'
        '    return cast("_Other", kind)\n\n\nasync def waited(kind: "_Kind"): ...\n\n\n'
        'made([], "a b", 1)\nprint(waited)\n'
    )
    assert unused({"src/ocrlayer/__main__.py": "import ocrlayer.a\n", "src/ocrlayer/a.py": module}) == []


def test_a_name_offered_again_by_a_package_is_used_through_it() -> None:
    sources = {
        "src/ocrlayer/__main__.py": "from ocrlayer.p import shown\n\nshown()\n",
        "src/ocrlayer/p/__init__.py": "from ocrlayer.p.inner import shown\n",
        "src/ocrlayer/p/inner.py": "def shown() -> None: ...\n\n\ndef hidden() -> None: ...\n",
    }
    assert unused(sources) == ["hidden"]


def test_entry_points_are_read_from_the_project_s_scripts() -> None:
    pyproject = '[project.scripts]\nx = "x.cli:main"\n\n[project.gui-scripts]\nx-ui = "x.ui:main"\n'
    assert entry_points(pyproject) == {"x.cli.main", "x.ui.main"}
    assert entry_points("[project]\n") == frozenset()


def test_the_repository_holds_no_unused_name() -> None:
    assert check_dead.main([]) == 0


def test_a_name_read_through_getattr_is_used() -> None:
    texts = {
        "src/ocrlayer/__main__.py": "import ocrlayer.a as a\n\ngetattr(a, 'shown')()\n",
        "src/ocrlayer/a.py": "def shown() -> None: ...\n\n\ndef hidden() -> None: ...\n",
    }
    assert [finding.problem for finding in dead(texts, frozenset())] == [
        "hidden is reached from no entry point or script"
    ]
