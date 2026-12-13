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
    assert unused(sources) == ["run", "Heads.run"]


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


def members(body: str, main: str = "") -> dict[str, str]:
    return {
        "src/ocrlayer/__main__.py": "import ocrlayer.a\n",
        "src/ocrlayer/a.py": f"{body}\n\n{main}",
    }


CLASS = (
    "class C:\n    def used(self) -> None: ...\n\n    def spare(self) -> None: ...\n\n"
    "    LIMIT = 3\n    size: int = 0\n"
)


def test_a_method_or_attribute_of_a_reached_class_that_no_reached_code_uses_is_found() -> None:
    main = "def main() -> None:\n    C().used()\n"
    assert unused(members(CLASS, main), frozenset({"ocrlayer.a.main"})) == ["C.spare", "C.LIMIT", "C.size"]


def test_the_place_of_a_member_is_its_line() -> None:
    main = "def main() -> None:\n    C().used()\n"
    found = dead(members(CLASS, main), frozenset({"ocrlayer.a.main"}))
    assert [(finding.path, finding.line) for finding in found] == [
        ("src/ocrlayer/a.py", 4),
        ("src/ocrlayer/a.py", 6),
        ("src/ocrlayer/a.py", 7),
    ]


def test_an_attribute_a_keyword_a_pattern_keyword_or_a_string_uses_a_name() -> None:
    main = (
        "def main(x: object) -> None:\n    x.spare\n    C(size=1)\n    match x:\n"
        "        case C(used=u):\n            ...\n"
        '    names = ["LIMIT"]\n'
    )
    assert unused(members(CLASS, main), frozenset({"ocrlayer.a.main"})) == []


def test_only_code_that_is_reached_uses_a_name() -> None:
    main = "def main() -> None:\n    C()\n\n\ndef lost() -> None:\n    C().used()\n    C().spare()\n"
    assert unused(members(CLASS, main), frozenset({"ocrlayer.a.main"})) == [
        "lost",
        "C.used",
        "C.spare",
        "C.LIMIT",
        "C.size",
    ]


def test_the_members_of_a_class_that_is_dead_are_not_listed_one_by_one() -> None:
    assert unused(members(CLASS)) == ["C"]


def test_a_member_whose_name_is_used_elsewhere_does_not_keep_a_dead_class_alive() -> None:
    body = (
        "class Live:\n    def run(self) -> None: ...\n\n\n"
        "class Dead:\n    def run(self) -> None: ...\n\n    def __len__(self) -> int: ...\n"
    )
    assert unused(members(body, "def main() -> None:\n    Live().run()\n"), frozenset({"ocrlayer.a.main"})) == ["Dead"]


def test_methods_that_only_call_each_other_or_themselves_are_dead() -> None:
    body = (
        "class C:\n    def ping(self) -> None:\n        self.pong()\n\n    def pong(self) -> None:\n"
        "        self.ping()\n\n    def again(self) -> None:\n        self.again()\n\n"
        "    def first(self) -> None:\n        self.second()\n\n    def second(self) -> None:\n        self.third()\n\n"
        "    def third(self) -> None: ...\n"
    )
    main = "def main() -> None:\n    C().first()\n"
    assert unused(members(body, main), frozenset({"ocrlayer.a.main"})) == ["C.ping", "C.pong", "C.again"]


def test_dunder_members_are_used_by_python() -> None:
    body = (
        "class C:\n    __slots__ = ('a',)\n\n    def __init__(self) -> None: ...\n\n"
        "    def __len__(self) -> int:\n        return 0\n"
    )
    assert unused(members(body, "def main() -> None:\n    C()\n"), frozenset({"ocrlayer.a.main"})) == []


def test_a_setter_is_the_same_member_as_its_getter() -> None:
    body = (
        "class C:\n    @property\n    def n(self) -> int:\n        return 0\n\n    @n.setter\n"
        "    def n(self, value: int) -> None: ...\n"
    )
    assert unused(members(body, "def main() -> None:\n    C()\n"), frozenset({"ocrlayer.a.main"})) == ["C.n"]
    assert unused(members(body, "def main() -> None:\n    C().n = 1\n"), frozenset({"ocrlayer.a.main"})) == []


def test_an_override_of_a_class_the_package_does_not_define_is_called_by_its_library() -> None:
    body = (
        "from html.parser import HTMLParser\nfrom typing import override\n\n\nclass P(HTMLParser):\n    @override\n"
        "    def handle_data(self, data: str) -> None: ...\n\n    def own(self) -> None: ...\n"
    )
    assert unused(members(body, "def main() -> None:\n    P()\n"), frozenset({"ocrlayer.a.main"})) == ["P.own"]


def test_an_override_of_a_class_of_the_package_is_used_when_its_name_is() -> None:
    body = (
        "from typing import override\n\n\nclass B:\n    def run(self) -> None: ...\n\n"
        "    def stop(self) -> None: ...\n\n\n"
        "class C(B):\n    @override\n    def run(self) -> None: ...\n\n    @override\n    def stop(self) -> None: ...\n"
    )
    main = "def main(b: B) -> None:\n    b.run()\n    C()\n"
    assert unused(members(body, main), frozenset({"ocrlayer.a.main"})) == ["B.stop", "C.stop"]


def test_a_member_of_a_protocol_is_the_contract_and_never_dead() -> None:
    body = (
        "from typing import Protocol\n\n\nclass P(Protocol):\n    def run(self) -> None: ...\n\n    NAME: str\n\n\n"
        "class Impl:\n    NAME = 'x'\n\n    def run(self) -> None: ...\n"
    )
    main = "def main(p: P) -> None:\n    p.run()\n    Impl()\n"
    assert unused(members(body, main), frozenset({"ocrlayer.a.main"})) == ["Impl.NAME"]


def test_a_member_used_by_a_member_that_is_used_is_used() -> None:
    body = (
        "class A:\n    def go(self) -> None:\n        B().step()\n\n\nclass B:\n    def step(self) -> None:\n"
        "        self.deep()\n\n    def deep(self) -> None: ...\n\n    def idle(self) -> None: ...\n"
    )
    main = "def main() -> None:\n    A().go()\n"
    assert unused(members(body, main), frozenset({"ocrlayer.a.main"})) == ["B.idle"]


def test_this_repository_has_no_dead_member() -> None:
    assert check_dead.main([]) == 0


def test_a_definition_named_by_its_dotted_path_in_a_string_is_used() -> None:
    sources = {
        "src/ocrlayer/__main__.py": 'import importlib\n\nPARTS = "ocrlayer.heavy.parts"\nprint(importlib, PARTS)\n',
        "src/ocrlayer/heavy.py": "def parts() -> None: ...\n\n\ndef unused() -> None: ...\n",
    }
    assert unused(sources) == ["unused"]
