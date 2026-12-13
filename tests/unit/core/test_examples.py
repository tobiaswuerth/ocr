from typing import cast

import pytest
from hypothesis import settings


def test_the_gate_draws_the_same_examples_on_every_run(pytestconfig: pytest.Config) -> None:
    asked = cast("str | None", pytestconfig.getoption("--hypothesis-profile"))
    assert settings.get_current_profile_name() == (asked or "ci")
    assert settings.get_profile("ci").derandomize


def test_a_release_can_draw_fresh_examples_reproducibly() -> None:
    fresh = settings.get_profile("fresh")
    assert not fresh.derandomize
    assert fresh.print_blob
    assert fresh.database is None
