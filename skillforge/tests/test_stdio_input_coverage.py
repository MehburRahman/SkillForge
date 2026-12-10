import json

import pytest

from src.agents.task_spec import TaskFormatError, _parse_stdio_contracts
from src.agents.task_spec_cache import TaskSpecCache

STATEMENT = ("You are given an array of integers nums and an integer target, return indices of the "
             "two numbers such that they add up to target.")


def contracts(layout, inputs=True, explicit=False):
    stdout = dict(explicit_in_statement=False, quoted_rules="", serialization="plain text",
                  layout="the two indices on one line, ascending, separated by a space",
                  whitespace="newline at end", empty_values="not allowed")
    stdin = dict(explicit_in_statement=explicit, quoted_rules="", serialization="plain text", layout=layout,
                 whitespace="single spaces, newline-terminated lines", empty_values="not allowed")
    data = {"stdin": stdin, "stdout": stdout}
    if inputs:
        data["inputs"] = [{"name": "nums", "type": "integer array"}, {"name": "target", "type": "integer"}]
    return json.dumps(data)


EXPECTED = ("a line with the number of elements of nums, then a line with the elements of nums "
            "separated by single spaces; a line with target")


def test_a_chosen_layout_that_leaves_out_an_input_is_replaced_by_the_standard_layout():
    # The real failure: an array-plus-target task described as "two integers per line".
    result = _parse_stdio_contracts(contracts("two integers per line, separated by a space"), STATEMENT)
    assert json.loads(result["input_format"])["layout"] == EXPECTED


def test_an_array_without_a_known_length_gets_the_standard_layout():
    result = _parse_stdio_contracts(contracts("nums separated by spaces; target after it"), STATEMENT)
    assert json.loads(result["input_format"])["layout"] == EXPECTED


def test_standard_layout_covers_matrices_and_string_lists():
    from src.agents.task_spec import canonical_stdin_layout
    layout = canonical_stdin_layout([{"name": "grid", "type": "integer matrix"},
                                     {"name": "words", "type": "string array"}, {"name": "k", "type": "integer"}])
    assert layout == ("a line with the number of rows and columns of grid separated by a space, then one line "
                      "per row of grid with its elements separated by single spaces; a line with the number of "
                      "elements of words, then one line per element of words; a line with k")


def test_malformed_input_lists_are_rejected():
    bad = json.loads(contracts("anything"))
    bad["inputs"] = [{"name": "", "type": "integer"}]
    with pytest.raises(TaskFormatError, match="inputs must list"):
        _parse_stdio_contracts(json.dumps(bad), STATEMENT)


def test_a_complete_layout_is_accepted():
    own = "line 1: n, the length of nums; line 2: the n elements of nums separated by spaces; line 3: target"
    result = _parse_stdio_contracts(contracts(own), STATEMENT)
    assert json.loads(result["input_format"])["layout"] == own          # the model's complete layout is kept


def test_stated_formats_and_older_responses_are_not_second_guessed():
    # Without an inputs list (older clients) the existing validation alone applies.
    _parse_stdio_contracts(contracts("line 1: n; line 2: n integers separated by spaces; line 3: target",
                                     inputs=False), STATEMENT)


def test_a_failed_selected_format_is_dropped_from_the_cache(tmp_path):
    cache = TaskSpecCache(tmp_path)
    client = type("C", (), {"model": "m", "generation_options": {}})()
    _, _, path = cache.entry(client, STATEMENT, "python")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{}")
    cache.discard(path)
    assert not path.exists()
    cache.discard(path)                     # discarding twice is harmless
