from pathlib import Path

from ocrlayer.app.events import Cancelled, Event, Failed, Found, PageRead, Skipped, Started, Submitted, Written
from ocrlayer.app.outlook import Outlook

BOOK, NOTES, SLIDES = Path("/shelf/book.pdf"), Path("/shelf/notes.pdf"), Path("/shelf/slides.pdf")


def outlook_after(*events: Event) -> Outlook:
    outlook = Outlook()
    for event in events:
        outlook(event)
    return outlook


def test_nothing_found_is_nothing_expected() -> None:
    assert outlook_after(Submitted(1, (BOOK,))).expected == 0


def test_the_unread_pages_of_open_files_are_expected() -> None:
    outlook = outlook_after(Found(1, BOOK), Started(1, BOOK, 300, 280), PageRead(1, BOOK, 1), PageRead(1, BOOK, 2))
    assert outlook.expected == 278


def test_files_not_opened_yet_are_expected_as_large_as_those_opened() -> None:
    outlook = outlook_after(
        Found(1, BOOK), Found(1, NOTES), Found(1, SLIDES), Started(1, BOOK, 40, 40), Started(1, NOTES, 20, 20)
    )
    assert outlook.expected == 40 + 20 + 30


def test_ended_files_are_no_longer_expected() -> None:
    outlook = outlook_after(
        Found(1, BOOK),
        Found(1, NOTES),
        Found(1, SLIDES),
        Started(1, BOOK, 10, 10),
        Written(1, BOOK, BOOK, 1.0),
        Started(1, NOTES, 10, 10),
        Failed(1, NOTES, "cannot be written"),
        Skipped(1, SLIDES, "has an OCR output already"),
    )
    assert outlook.expected == 0


def test_a_file_skipped_before_it_was_found_changes_nothing() -> None:
    assert outlook_after(Skipped(1, BOOK, "is an OCR output")).expected == 0


def test_cancelled_files_are_no_longer_expected() -> None:
    outlook = outlook_after(Found(1, BOOK), Found(1, NOTES), Started(1, BOOK, 10, 10), Cancelled(1, BOOK))
    assert outlook.expected == 10
    outlook(Cancelled(1, NOTES))
    assert outlook.expected == 0


def test_a_file_that_fails_mid_read_takes_its_unread_pages_out_of_the_outlook() -> None:
    outlook = outlook_after(Found(1, BOOK), Started(1, BOOK, 10, 10), *(PageRead(1, BOOK, read) for read in (1, 2, 3)))
    assert outlook.expected == 7
    outlook(Failed(1, BOOK, "cannot be written"))
    assert outlook.expected == 0
