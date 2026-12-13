import ast

from tools.canonical import imports_resolved, unquoted

SOURCE = 'from typing import cast\n\nimport os as system\n\nX: "int" = cast("int", system.sep)\n'


def test_the_rewrites_change_the_tree_they_are_given_instead_of_copying_it() -> None:
    tree = ast.parse(SOURCE)
    assert unquoted(tree) is tree
    assert imports_resolved(tree) is tree
    assert "os.sep" in ast.unparse(tree)
    assert '"int"' not in ast.unparse(tree)
