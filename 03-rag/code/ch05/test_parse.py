"""Run from the code/ folder:  python -m pytest ch05 -q"""

from ch05 import contract
from ch05.layout_parse import parse
from ch05.naive_extract import naive_text
from ch05.quality_check import clause_numbers, markdown_tables, passes


def test_layout_parse_recovers_clause_order():
    assert clause_numbers(parse().to_markdown()) == contract.CLAUSE_NUMBERS


def test_layout_parse_keeps_empty_cells():
    table = markdown_tables(parse().to_markdown())[0]
    assert table[3] == ["Premium support", "", "9,800", "10,300"]


def test_every_element_has_a_page_and_clauses_have_a_section():
    for element in parse().elements:
        assert element.page in (1, 2)
        if element.label and element.kind == "paragraph":
            assert element.section_path[0].startswith(element.label.split(".")[0] + ".")


def test_gate_rejects_naive_text_and_accepts_layout_parse():
    assert not passes(naive_text())
    assert passes(parse().to_markdown())
