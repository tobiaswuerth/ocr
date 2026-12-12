from ocrlayer.core.blocks import WHOLE_PAGE, Block, Box, blocks_of

GROUNDED = """![title](80,70,920,140) # Company report 2025

![text](80,175,920,225)
Revenue rose 20%.

![image](80,285,460,545)
A solar-powered factory.

![chart](540,285,920,545)
<table><tr><th>Year</th><th>Sales</th></tr><tr><td>2025</td><td>12</td></tr></table>
"""


def test_each_grounded_block_keeps_its_label_box_and_text_in_reading_order() -> None:
    assert blocks_of(GROUNDED) == (
        Block("title", Box(0.08, 0.07, 0.92, 0.14), "# Company report 2025"),
        Block("text", Box(0.08, 0.175, 0.92, 0.225), "Revenue rose 20%."),
        Block("image", Box(0.08, 0.285, 0.46, 0.545), "A solar-powered factory."),
        Block(
            "chart",
            Box(0.54, 0.285, 0.92, 0.545),
            "<table><tr><th>Year</th><th>Sales</th></tr><tr><td>2025</td><td>12</td></tr></table>",
        ),
    )


def test_a_continued_block_is_read_like_any_other() -> None:
    assert blocks_of("![text+](0,0,1000,100) the rest of a sentence.") == (
        Block("text", Box(0, 0, 1, 0.1), "the rest of a sentence."),
    )


def test_text_before_any_box_covers_the_whole_page() -> None:
    assert blocks_of("Plain transcription.\n\n![text](0,500,1000,600) Then a box.") == (
        Block("text", WHOLE_PAGE, "Plain transcription."),
        Block("text", Box(0, 0.5, 1, 0.6), "Then a box."),
    )


def test_output_without_boxes_is_one_block_of_the_whole_page() -> None:
    assert blocks_of("Just text\non two lines.\n") == (Block("text", WHOLE_PAGE, "Just text\non two lines."),)


def test_nothing_read_is_no_block() -> None:
    assert blocks_of("") == ()
    assert blocks_of("  \n\n ") == ()


def test_an_empty_text_block_is_dropped_but_an_empty_picture_is_kept() -> None:
    assert blocks_of("![text](0,0,10,10)\n\n![image](0,20,10,30)\n") == (Block("image", Box(0, 0.02, 0.01, 0.03), ""),)


def test_boxes_are_put_in_order_and_kept_within_the_page() -> None:
    assert blocks_of("![text](900,800,100,1200) upside down") == (Block("text", Box(0.1, 0.8, 0.9, 1), "upside down"),)


def test_a_box_without_area_gets_the_least_area() -> None:
    (block,) = blocks_of("![text](1000,1000,1000,1000) a point")
    assert block.box == Box(0.999, 0.999, 1, 1)


def test_a_marker_inside_a_line_is_text() -> None:
    assert blocks_of("See ![image](1,2,3,4) here.") == (Block("text", WHOLE_PAGE, "See ![image](1,2,3,4) here."),)


def test_unknown_labels_are_kept() -> None:
    assert blocks_of("![signature](0,0,100,100) J. Doe") == (Block("signature", Box(0, 0, 0.1, 0.1), "J. Doe"),)


def test_a_box_without_width_inside_the_page_grows_to_the_right() -> None:
    (block,) = blocks_of("![text](500,100,500,200) a line")
    assert block.box == Box(0.5, 0.1, 0.501, 0.2)
