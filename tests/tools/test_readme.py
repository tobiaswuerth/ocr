import re

from tools.findings import read

LINK = re.compile(r"\]\(([^)\s]+)")
ABSOLUTE = ("https://", "#")


def test_the_readme_links_only_to_absolute_addresses_as_pypi_shows_it() -> None:
    targets = [found.group(1) for found in LINK.finditer(read("README.md"))]
    assert targets
    assert [target for target in targets if not target.startswith(ABSOLUTE)] == []
