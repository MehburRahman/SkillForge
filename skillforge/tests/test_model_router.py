from types import SimpleNamespace

from src.agents.llm_client import build_clients
from src.agents.model_router import LARGE_MODEL, SMALL_MODEL, ModelRouter, RoutedClient
from src.agents.test_generator import TestCase as GeneratedCase, TestSuite as GeneratedSuite
from src.reinforcement_loop import run_candidate_refinement_loop
from test_reinforcement_loop import FakeRepairClient


class Model:
    def __init__(self, name):
        self.model, self.released, self.generation_options = name, 0, {}

    def release(self):
        self.released += 1


def spec(difficulty="", statement="Add two numbers."):
    return SimpleNamespace(difficulty=difficulty, problem_statement=statement)


def test_prediction_uses_difficulty_and_task_facts():
    cases = [
        (spec("easy"), "python", "stdio", SMALL_MODEL),
        (spec("medium"), "python", "function", SMALL_MODEL),
        (spec("hard"), "python", "stdio", LARGE_MODEL),
        (spec("easy"), "scala", "stdio", LARGE_MODEL),
        (spec(""), "python", "http", LARGE_MODEL),
        (spec("easy", "x" * 3000), "python", "stdio", LARGE_MODEL),
    ]
    for task, language, mode, expected in cases:
        router = ModelRouter(Model(SMALL_MODEL), Model(LARGE_MODEL))
        event = router.choose(task, language=language, execution_mode=mode)
        assert event.model == expected, (task, language, mode)
        assert event.reason
    router = ModelRouter(Model(SMALL_MODEL), Model(LARGE_MODEL))
    router.choose(spec("hard"))
    assert router.small.released == 1          # the small model is unloaded before the large one runs


def test_escalation_keeps_at_least_one_large_attempt():
    assert ModelRouter.escalate_after(1) is None       # one attempt: nothing to escalate to
    assert ModelRouter.escalate_after(3) == 1
    assert ModelRouter.escalate_after(6) == 2

    router = ModelRouter(Model(SMALL_MODEL), Model(LARGE_MODEL))
    router.choose(spec("easy"))
    assert router.record_failure(1, 6) is None          # first failure of six: stay small
    event = router.record_failure(2, 6)
    assert event.kind == "escalated" and event.model == LARGE_MODEL and event.attempt_number == 3
    assert router.record_failure(3, 6) is None          # already on the large model
    assert [e["kind"] for e in router.summary()] == ["selected", "escalated"]


def test_each_task_starts_fresh_after_an_earlier_escalation():
    # One router serves a whole benchmark run; task 1's escalation must not decide task 2.
    router = ModelRouter(Model(SMALL_MODEL), Model(LARGE_MODEL))
    router.choose(spec("easy"))
    assert router.record_failure(1, 3).model == LARGE_MODEL
    event = router.choose(spec("easy"))
    assert event.model == SMALL_MODEL and router.model == SMALL_MODEL
    assert router.large.released == 1                   # the large model is unloaded again
    assert [e["kind"] for e in router.summary()] == ["selected"]   # route of this task only
    assert router.record_failure(1, 3).kind == "escalated"         # failure count restarted


def test_routed_client_settings_reach_both_models_and_tests_stay_small():
    small, large = Model(SMALL_MODEL), Model(LARGE_MODEL)
    client = RoutedClient(ModelRouter(small, large))
    client.generation_options = {"num_ctx": 8192}
    assert small.generation_options == large.generation_options == {"num_ctx": 8192}
    assert client.model == SMALL_MODEL
    assert client.for_tests() is small


def test_build_clients_auto_routes_between_7b_and_14b():
    generator, judge = build_clients(model="auto")
    assert isinstance(generator, RoutedClient) and judge is None
    assert (generator.router.small.model, generator.router.large.model) == (SMALL_MODEL, LARGE_MODEL)


class SmallModel(FakeRepairClient):
    """Analyses the task, then keeps writing a wrong program."""
    model = SMALL_MODEL

    def __init__(self, difficulty=""):
        self.difficulty, self.released, self.calls = difficulty, 0, 0

    def release(self):
        self.released += 1

    def generate(self, prompt, system=None, temperature=0.2, **kwargs):
        self.calls += 1
        if "problem analyzer" in (system or "").lower():
            return ('{"problem_type": "math", "constraints": "two integers", "selected_max_attempts": 3,'
                    f' "attempt_budget_reason": "A couple of repairs may help.", "difficulty": "{self.difficulty}",'
                    ' "examples": []}')
        return "print(0)"


class LargeModel:
    model = LARGE_MODEL

    def __init__(self):
        self.calls, self.released = 0, 0

    def release(self):
        self.released += 1

    def generate(self, prompt, system=None, temperature=0.2, **kwargs):
        self.calls += 1
        return "```python\na, b = map(int, input().split())\nprint(a + b)\n```"


def _suite():
    return GeneratedSuite([GeneratedCase(input="2 3", expected_output="5", category="normal")])


def test_solve_loop_starts_small_and_escalates_after_a_failure():
    small, large = SmallModel("easy"), LargeModel()

    result = run_candidate_refinement_loop(
        client=RoutedClient(ModelRouter(small, large)),
        problem_statement="Read two integers and print their sum.",
        trusted_test_suite=_suite(),
    )

    assert result.success and result.attempt_budget == 3
    assert [a.candidate.model_name for a in result.attempts] == [SMALL_MODEL, LARGE_MODEL]
    assert [step["kind"] for step in result.model_route] == ["selected", "escalated"]
    assert small.released == 1 and large.calls >= 1


def test_solve_loop_starts_on_the_large_model_for_a_hard_task():
    small, large = SmallModel("hard"), LargeModel()

    result = run_candidate_refinement_loop(
        client=RoutedClient(ModelRouter(small, large)),
        problem_statement="Read two integers and print their sum.",
        trusted_test_suite=_suite(),
    )

    assert result.success
    assert [a.candidate.model_name for a in result.attempts] == [LARGE_MODEL]
    assert small.calls == 1                       # only the analysis ran on the small model
    assert result.model_route[0]["model"] == LARGE_MODEL and "rated it hard" in result.model_route[0]["reason"]


def test_auto_still_escalates_when_the_benchmark_wraps_the_client():
    # Benchmarks wrap the generator in CallCountingClient; the router must still be
    # found (it was not, so benchmark "auto" runs never used the larger model).
    from src.agents.llm_client import CallCountingClient

    small, large = SmallModel("easy"), LargeModel()
    result = run_candidate_refinement_loop(
        client=CallCountingClient(RoutedClient(ModelRouter(small, large))),
        problem_statement="Read two integers and print their sum.",
        trusted_test_suite=_suite(),
    )
    assert result.success
    assert [a.candidate.model_name for a in result.attempts] == [SMALL_MODEL, LARGE_MODEL]
    assert [step["kind"] for step in result.model_route] == ["selected", "escalated"]


class CorrectSmallModel(SmallModel):
    """Writes a correct program, so only the advisory judge can object."""

    def generate(self, prompt, system=None, temperature=0.2, **kwargs):
        answer = super().generate(prompt, system=system, temperature=temperature, **kwargs)
        return answer if answer != "print(0)" else "a, b = map(int, input().split())\nprint(a + b)"


def test_a_judge_only_objection_is_repaired_on_the_same_model():
    from test_reinforcement_loop import AdvisoryJudgeClient
    small, large = CorrectSmallModel("easy"), LargeModel()
    result = run_candidate_refinement_loop(
        client=RoutedClient(ModelRouter(small, large)),
        judge_client=AdvisoryJudgeClient([AdvisoryJudgeClient.response("EDGE_CASE", issues=True),
                                          AdvisoryJudgeClient.response()]),
        problem_statement="Read two integers and print their sum.",
        trusted_test_suite=_suite(),
    )
    assert result.attempts[0].evaluation_report.functional_grade.passed_all
    assert {a.candidate.model_name for a in result.attempts} == {SMALL_MODEL}
    assert [step["kind"] for step in result.model_route] == ["selected"]
    assert large.calls == 0


def test_a_new_task_analyses_on_the_small_model_after_an_escalated_one():
    small, large = SmallModel("easy"), LargeModel()
    router = ModelRouter(small, large)
    router._switch(large)                      # left over from the previous task
    run_candidate_refinement_loop(
        client=RoutedClient(router),
        problem_statement="Read two integers and print their sum.",
        trusted_test_suite=_suite(),
    )
    assert small.calls >= 2                    # analysis + first candidate on the small model
    assert [step["kind"] for step in router.summary()] == ["selected", "escalated"]
