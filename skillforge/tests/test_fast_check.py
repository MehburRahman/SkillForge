"""Easy tasks: one quick test call when the draft passes it, else the full checks."""
from dataclasses import replace

import pytest

import src.reinforcement_loop as loop
from src.agents.differential import expand_suite
from src.agents.test_generator import build_test_suite, generate_quick_tests
from src.reinforcement_loop import run_candidate_refinement_loop
from tests.test_executable_test_oracle import case, reference, spec
from tests.test_generated_test_review import SequenceClient
from tests.test_separate_test_model import SolverClient

INPUTS = [dict(input='3 1 2 3', category='normal'), dict(input='2 -4 7', category='edge'),
          dict(input='1 13', category='normal')]
# A reference that answers every input with the product: disagrees with the sum.
WRONG_REFERENCE = ('def solve_input(input_text: str) -> str:\n'
                   '    import math\n'
                   '    return str(math.prod(int(t) for t in input_text.split()[1:]))\n')


class Judge:
    model = 'llama3.1:8b'

    def __init__(self):
        self.calls = 0

    def generate(self, *args, **kwargs):
        self.calls += 1
        raise AssertionError('the fast path must not call the judge')


@pytest.fixture
def rated(monkeypatch):
    """Rate every analysed task with the given difficulty."""
    def rate(difficulty):
        real = loop.parse_task
        monkeypatch.setattr(loop, 'parse_task', lambda *a, **k: replace(real(*a, **k), difficulty=difficulty))
    return rate


def full_suite():
    suite = build_test_suite([case(), case('2 5 6', '11'), case('0', '0')])
    suite.validation = dict(status='model_agreement')
    return suite


def solve(tests, judge=None, **options):
    stages = []
    result = run_candidate_refinement_loop(SolverClient(), spec().problem_statement, test_client=tests,
                                           judge_client=judge, max_attempts=1,
                                           on_stage=lambda name, data: stages.append(name), **options)
    return result, stages


def test_an_easy_task_whose_draft_passes_the_quick_tests_skips_the_rest(rated, monkeypatch):
    rated('easy')
    monkeypatch.setattr(loop, 'generate_tests', lambda *a, **k: pytest.fail('full checks must not run'))
    tests, judge = SequenceClient([INPUTS, reference()]), Judge()
    result, stages = solve(tests, judge, check_depth='auto')
    assert result.success and len(tests.requests) == 2 and judge.calls == 0
    assert result.test_model_calls == 2        # the inputs, then the reference that answers them
    assert [c.expected_output for c in result.test_suite.cases] == ['6', '3', '13']   # executed, not guessed
    assert result.test_suite.validation['status'] == 'fast_check'
    assert 'model judge' in result.test_suite.validation['skipped']
    assert stages.index('fast_check') < stages.index('fast_check_passed') < stages.index('tests_ready')


def test_a_failed_quick_test_falls_back_to_the_full_checks(rated, monkeypatch):
    rated('easy')
    full = []
    monkeypatch.setattr(loop, 'generate_tests', lambda *a, **k: full.append(1) or full_suite())
    tests = SequenceClient([INPUTS, reference(WRONG_REFERENCE)])   # the reference disagrees with the draft
    result, stages = solve(tests, check_depth='auto')
    assert full == [1] and 'fast_check_escalated' in stages and 'fast_check_passed' not in stages
    assert result.success and result.test_suite.validation['status'] == 'model_agreement'
    assert result.test_model_calls == 2        # the quick calls still count (the full ones are stubbed)


@pytest.mark.parametrize('difficulty, depth', [('medium', 'auto'), ('hard', 'auto'), ('', 'auto'), ('easy', 'full')])
def test_only_easy_tasks_in_auto_mode_take_the_fast_path(rated, monkeypatch, difficulty, depth):
    rated(difficulty)
    monkeypatch.setattr(loop, 'generate_tests', lambda *a, **k: full_suite())
    monkeypatch.setattr(loop, 'generate_quick_tests', lambda *a, **k: pytest.fail('no fast path here'))
    result, stages = solve(SequenceClient([]), check_depth=depth)
    assert result.success and 'fast_check' not in stages


def test_library_callers_keep_the_full_checks_by_default(rated, monkeypatch):
    rated('easy')                              # benchmarks and the CLI stay comparable
    monkeypatch.setattr(loop, 'generate_tests', lambda *a, **k: full_suite())
    result, stages = solve(SequenceClient([]))
    assert 'fast_check' not in stages
    with pytest.raises(ValueError, match='check_depth'):
        solve(SequenceClient([]), check_depth='quick')


def test_quick_tests_take_answers_from_the_executed_reference_and_drop_invalid_inputs():
    invalid = [*INPUTS, dict(input='99 1', category='weird')]       # count out of bounds; odd label
    suite = generate_quick_tests(SequenceClient([invalid, reference()]), spec())
    assert [(c.input, c.expected_output) for c in suite.cases] == [('3 1 2 3', '6'), ('2 -4 7', '3'), ('1 13', '13')]
    with pytest.raises(ValueError, match='quick test'):
        generate_quick_tests(SequenceClient([INPUTS[:2], reference()]), spec())


def test_random_checks_keep_the_batch_when_one_label_or_input_is_odd(tmp_path):
    class Builder:
        def generate(self, *args, **kwargs):
            return ('def build_inputs():\n    return [dict(input="2 4 5", category="random"),\n'
                    '            dict(input="x", category="normal"), dict(input="1 9", category="edge")]')

    class Oracle:
        code = 'reference'

        def _execute(self, suite):
            return [dict(input_valid=c.input != 'x', expected_output='9' if c.input != 'x' else '')
                    for c in suite.cases]

    suite = build_test_suite([case()])
    suite.validation = {}
    expand_suite(Builder(), spec().problem_statement, suite, Oracle(), count=3, seed=1)
    assert [c.input for c in suite.cases] == ['3 1 2 3', '2 4 5', '1 9']
    assert [c.category for c in suite.cases[1:]] == ['normal', 'edge']
    assert suite.validation['differential']['added'] == 2
    assert suite.validation['differential']['rejected_inputs'] == 1
