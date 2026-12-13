from ocrlayer.core.tables import tables_as_markdown

PANDAS_STYLE = """<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Sample</th>
      <th>Mass (g)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>S-01</td>
      <td>1.11</td>
    </tr>
    <tr>
      <td>S-02</td>
      <td>94.98</td>
    </tr>
  </tbody>
</table>"""


def test_a_simple_table_becomes_markdown() -> None:
    assert tables_as_markdown(PANDAS_STYLE) == "| Sample | Mass (g) |\n| --- | --- |\n| S-01 | 1.11 |\n| S-02 | 94.98 |"


def test_without_header_cells_the_first_row_heads_the_table() -> None:
    html = "<table><tr><td>a</td><td>b</td></tr><tr><td>c</td><td>d</td></tr></table>"
    assert tables_as_markdown(html) == "| a | b |\n| --- | --- |\n| c | d |"


def test_text_around_tables_stays_where_it_was() -> None:
    html = "Before.\n<table><tr><th>x</th></tr><tr><td>1</td></tr></table>\nAfter."
    assert tables_as_markdown(html) == "Before.\n| x |\n| --- |\n| 1 |\nAfter."


def test_bars_line_breaks_inline_tags_and_entities_survive_in_cells() -> None:
    html = (
        "<table><tr><th>a|b</th><th>R&amp;D</th></tr>"
        "<tr><td>one<br>two</td><td><b>bold</b> x<sup>2</sup></td></tr></table>"
    )
    assert tables_as_markdown(html) == "| a\\|b | R&D |\n| --- | --- |\n| one<br>two | bold x2 |"


def test_short_rows_are_filled_with_empty_cells() -> None:
    html = "<table><tr><th>a</th><th>b</th><th>c</th></tr><tr><td>1</td></tr></table>"
    assert tables_as_markdown(html) == "| a | b | c |\n| --- | --- | --- |\n| 1 |  |  |"


def test_merged_cells_keep_html_without_layout_noise() -> None:
    html = """<table border="1">
      <tr><th colspan="2">Both</th></tr>
      <tr><td rowspan="2">tall</td><td>x</td></tr>
      <tr><td>y</td></tr>
    </table>"""
    assert tables_as_markdown(html) == (
        '<table><tr><th colspan="2">Both</th></tr><tr><td rowspan="2">tall</td><td>x</td></tr>'
        "<tr><td>y</td></tr></table>"
    )


def test_an_empty_table_leaves_nothing() -> None:
    assert tables_as_markdown("a <table>\n</table> b") == "a  b"


def test_an_unclosed_or_nested_table_is_left_as_it_was() -> None:
    unclosed = "<table><tr><td>a</td></tr>"
    nested = "<table><tr><td><table><tr><td>x</td></tr></table></td></tr></table>"
    assert tables_as_markdown(unclosed) == unclosed
    assert tables_as_markdown(nested) == nested


def test_text_without_tables_is_unchanged() -> None:
    assert tables_as_markdown("$$x^2$$ and | bars |") == "$$x^2$$ and | bars |"


def test_a_cell_outside_any_row_opens_one() -> None:
    assert tables_as_markdown("<table><td>a</td><td>b</td></table>") == "| a | b |\n| --- | --- |"


def test_cells_and_rows_without_end_tags_keep_their_text() -> None:
    converted = tables_as_markdown("<table><tr><td>a<td>b<tr><td>c<td>d</table>")
    assert converted == "| a | b |\n| --- | --- |\n| c | d |"


def test_a_span_that_is_no_number_is_written_escaped() -> None:
    converted = tables_as_markdown("<table><tr><td colspan='2\" x=\"y'>a</td></tr></table>")
    assert converted == '<table><tr><td colspan="2&quot; x=&quot;y">a</td></tr></table>'


def test_a_less_than_sign_that_opens_no_tag_is_text() -> None:
    converted = tables_as_markdown("<table><tr><td>x<y</td><td>$a<b$</td><td>1 < 2</td></tr></table>")
    assert converted == "| x<y | $a<b$ | 1 < 2 |\n| --- | --- | --- |"


def test_text_outside_the_cells_moves_before_the_table() -> None:
    converted = tables_as_markdown("<table><caption>Table 3. Yields</caption><tr><td>1</td></tr></table>")
    assert converted == "Table 3. Yields\n| 1 |\n| --- |"


def test_a_table_gets_lines_of_its_own() -> None:
    assert tables_as_markdown("x<table><tr><td>1</td></tr></table>after") == "x\n| 1 |\n| --- |\nafter"


def test_signs_that_only_look_like_a_tag_are_text() -> None:
    converted = tables_as_markdown('<table><tr><td>a<b and c>d</td><td><b>bold</b> <td colspan="1">e</tr></table>')
    assert converted == "| a<b and c>d | bold | e |\n| --- | --- | --- |"


def test_a_span_written_without_quotes_still_merges_cells() -> None:
    converted = tables_as_markdown("<table><tr><td colspan=2>a</td></tr><tr><td>b</td><td>c</td></tr></table>")
    assert converted == '<table><tr><td colspan="2">a</td></tr><tr><td>b</td><td>c</td></tr></table>'
