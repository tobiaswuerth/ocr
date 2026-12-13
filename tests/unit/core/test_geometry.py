import math

import pytest
from hypothesis import given
from hypothesis import strategies as st

from ocrlayer.core.blocks import Box
from ocrlayer.core.geometry import Frame, Matrix, shown


def apply(matrix: Matrix, x: float, y: float) -> tuple[float, float]:
    a, b, c, d, e, f = matrix
    return a * x + c * y + e, b * x + d * y + f


CROP = (10.0, 20.0, 210.0, 320.0)


@pytest.mark.parametrize(
    "turns, size, corners",
    [
        (0, (200, 300), {(0, 0): (10, 20), (200, 0): (210, 20), (0, 300): (10, 320)}),
        (1, (300, 200), {(0, 0): (210, 20), (300, 0): (210, 320), (0, 200): (10, 20)}),
        (2, (200, 300), {(0, 0): (210, 320), (200, 0): (10, 320), (0, 300): (210, 20)}),
        (3, (300, 200), {(0, 0): (10, 320), (300, 0): (10, 20), (0, 200): (210, 320)}),
    ],
)
def test_the_page_as_shown_maps_onto_its_user_space(
    turns: int, size: tuple[float, float], corners: dict[tuple[float, float], tuple[float, float]]
) -> None:
    frame = Frame(CROP, turns)
    assert (frame.width, frame.height) == size
    for place, user in corners.items():
        assert apply(frame.to_user, *place) == pytest.approx(user)


def test_a_box_is_measured_in_points_of_the_page_as_shown() -> None:
    frame = Frame(CROP, 1)
    assert frame.points(Box(0.1, 0.25, 0.5, 0.75)) == pytest.approx((30, 50, 150, 150))


@given(
    st.tuples(*[st.floats(-1000, 1000)] * 2),
    st.tuples(*[st.floats(1, 1000)] * 2),
    st.integers(0, 3),
    st.tuples(*[st.floats(0, 1)] * 2),
)
def test_a_point_comes_back_from_user_space_as_the_same_share_of_the_page(
    origin: tuple[float, float], size: tuple[float, float], turns: int, share: tuple[float, float]
) -> None:
    left, bottom = origin
    frame = Frame((left, bottom, left + size[0], bottom + size[1]), turns)
    shown = (share[0] * frame.width, (1 - share[1]) * frame.height)
    back = frame.share(*apply(frame.to_user, *shown))
    assert math.isclose(back[0], share[0], abs_tol=1e-9)
    assert math.isclose(back[1], share[1], abs_tol=1e-9)


def test_turns_beyond_a_full_turn_wrap_around() -> None:
    assert Frame(CROP, 5) == Frame(CROP, 1)
    assert Frame(CROP, -1) == Frame(CROP, 3)


def test_a_crop_box_outside_the_media_box_shows_nothing() -> None:
    assert Frame(shown((700, 0, 800, 100), (0, 0, 612, 792)), 0).area == 0
    assert Frame(shown((0, 800, 100, 900), (0, 0, 612, 792)), 0).area == 0
