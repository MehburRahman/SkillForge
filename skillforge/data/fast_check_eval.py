"""Measure the easy-task fast path against the full checks on hidden tests.

MBPP+ hidden tasks are function tasks; the fast path applies to stdio tasks, so each
task is restated as a stdio program (one line: the arguments as a Python tuple
literal; output: repr of the result) and its hidden assertions become stdin/stdout
cases. Only tasks the analysis rates easy are used (others never take the fast path).
Each task is solved twice with the UI's settings, check_depth auto and full, and
both final programs are graded on the hidden cases, which the model never sees.

Usage (from skillforge/): ../venv/bin/python -u data/fast_check_eval.py [N] [OUT.jsonl]
Resumable: tasks already in OUT are skipped.
"""
import ast
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.agents.llm_client import build_clients, LLMClient                      # noqa: E402
from src.agents.task_spec_cache import TaskSpecCache                             # noqa: E402
from src.agents.test_generator import TestSuite, TestCase                        # noqa: E402
from src.reinforcement_loop import run_candidate_refinement_loop                 # noqa: E402
from src.verifier.outcome_verifier import verify                                 # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CONTEXT = 8192
JUDGE = 'llama3.1:8b'
RANDOM_CHECKS = 32


def plain(value):
    """Values whose repr is a stable, exact expected output (no floats or sets)."""
    if isinstance(value, bool) or value is None or isinstance(value, (int, str)):
        return True
    if isinstance(value, (list, tuple)):
        return all(plain(v) for v in value)
    if isinstance(value, dict):
        return all(plain(k) and plain(v) for k, v in value.items())
    return False


def parse(assertion):
    lines = dict(line.split(' = ', 1) for line in assertion.split('\n')[:2])
    return ast.literal_eval(lines['_sf_args']), ast.literal_eval(lines['_sf_expected'])


def stdio_task(task):
    cases = [parse(item['assertion']) for item in task['hidden_tests']]
    example_args, _ = parse(task['visible_tests'][0]['assertion'])
    if not all(plain(args) and plain(expected) for args, expected in cases):
        return None
    statement = task['problem_statement'].split('\n\nImplement this Python function:')[0]
    entry = task['entry_point']
    statement += (f"\n\nWrite a complete Python program (not just the function). Input: one line holding "
                  f"the arguments of {entry} as a Python tuple literal, for example {example_args!r}; read it "
                  f"with ast.literal_eval. Output: print repr() of the result, that is "
                  f"print(repr({entry}(*args))).")
    hidden = TestSuite(cases=[TestCase(input=repr(args) + '\n', expected_output=repr(expected), category='normal')
                              for args, expected in cases])
    return statement, hidden


def solve(statement, depth, cache):
    client, judge = build_clients(model='auto', judge_model=JUDGE, context_window=CONTEXT)
    for c in (client, judge):
        c.generation_options = {**getattr(c, 'generation_options', {}), 'num_ctx': CONTEXT}
    stages = []
    started = time.perf_counter()
    result = run_candidate_refinement_loop(
        client, statement, language='python', execution_mode='stdio', judge_client=judge,
        judge_only_passing=True, task_spec_cache=cache, test_generation_method='program',
        differential_cases=RANDOM_CHECKS, seed=42, check_depth=depth,
        on_stage=lambda name, data: stages.append(name))
    return result, time.perf_counter() - started, stages


def main():
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / 'data' / 'fast_check_eval.jsonl'
    done = {json.loads(line)['task_id'] for line in out.read_text().splitlines()} if out.exists() else set()
    data = json.loads((ROOT / 'benchmark' / 'mbpp_plus_240_python.json').read_text())
    cache = TaskSpecCache(ROOT / 'data' / 'task_spec_cache')
    analyst = LLMClient('qwen2.5-coder:7b', context_window=CONTEXT)
    selected = len(done)
    for task in (t for t in data['tasks'] if t['split'] == 'hidden'):
        if selected >= count:
            break
        if task['task_id'] in done:
            continue
        converted = stdio_task(task)
        if converted is None:
            print(task['task_id'], 'skipped: float/set outputs', flush=True)
            continue
        statement, hidden = converted
        spec, _, _ = cache.get_or_analyze(analyst, statement, 'python', execution_mode='stdio', entry_point=None)
        if (spec.difficulty or '').lower() != 'easy':
            print(task['task_id'], f'skipped: rated {spec.difficulty or "unrated"}', flush=True)
            continue
        selected += 1
        record = dict(task_id=task['task_id'], hidden_cases=len(hidden.cases))
        for depth in ('auto', 'full'):
            try:
                result, seconds, stages = solve(statement, depth, cache)
                code = result.best_code or ''
                graded = verify(code, hidden, language='python', execution_mode='stdio') if code else None
                record[depth] = dict(
                    seconds=round(seconds, 1), model_calls=result.model_calls,
                    path=('fast' if 'fast_check_passed' in stages else
                          'escalated' if 'fast_check_escalated' in stages else 'full'),
                    status=result.best_attempt.evaluation_report.status if result.best_attempt else 'unverified',
                    visible_pass=bool(result.success),
                    hidden_passed=graded.passed if graded else 0,
                    hidden_pass_all=bool(graded and graded.passed == graded.total))
            except Exception as exc:  # noqa: BLE001 - record and continue the measurement
                record[depth] = dict(error=f'{type(exc).__name__}: {exc}'[:300])
            print(task['task_id'], depth, record[depth], flush=True)
        with out.open('a') as handle:
            handle.write(json.dumps(record) + '\n')


if __name__ == '__main__':
    main()
