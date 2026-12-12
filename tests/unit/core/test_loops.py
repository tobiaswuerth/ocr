from hypothesis import given
from hypothesis import strategies as st

from ocrlayer.core.loops import LONGEST_PERIOD, LOOP_LENGTH, looping, without_loop


def test_a_tail_repeating_one_phrase_is_a_loop() -> None:
    tokens = [*range(100), *([7, 8, 9] * 100)]
    assert looping(tokens)


def test_a_tail_shorter_than_the_loop_length_is_no_loop() -> None:
    assert not looping([1] * (LOOP_LENGTH - 1))
    assert looping([1] * LOOP_LENGTH)


def test_a_period_longer_than_the_longest_is_no_loop() -> None:
    period = list(range(LONGEST_PERIOD + 1))
    assert not looping(period * 10)
    assert looping(period[:-1] * 10)


def test_varied_text_is_no_loop() -> None:
    assert not looping(list(range(1000)))


def test_the_loop_is_cut_after_its_first_round() -> None:
    head = list(range(100, 150))
    assert without_loop([*head, *([7, 8, 9] * 100), 7]) == [*head, 7, 8, 9]


def test_without_a_loop_nothing_is_cut() -> None:
    assert without_loop(list(range(500))) == list(range(500))


def test_text_loops_are_cut_as_well() -> None:
    assert without_loop("Intro. " + "ab " * 200) == "Intro. ab"


@given(st.lists(st.integers(0, 5), max_size=40), st.lists(st.integers(0, 5), min_size=1, max_size=LONGEST_PERIOD))
def test_a_cut_loop_keeps_the_head_and_one_round(head: list[int], period: list[int]) -> None:
    rounds = LOOP_LENGTH // len(period) + 2
    cut = without_loop(head + period * rounds)
    assert not looping(cut) or len(cut) < LOOP_LENGTH
    assert (head + period * rounds)[: len(cut)] == cut
    assert len(cut) <= len(head) + len(period)
