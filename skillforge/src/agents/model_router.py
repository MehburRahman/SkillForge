"""Automatic choice between a small and a large local code model.

Two signals decide which model writes the code:

1. Predict: after the small model analyses the task, its difficulty rating and
   facts about the task (language, execution mode, size) select the starting model.
2. Escalate: if the small model's candidates keep failing, the remaining attempts
   switch to the large model. This uses observed failures, not a guess.

Only one model is resident at a time on a 16 GB machine, so the model being left
is unloaded before the other one is used.
"""

from __future__ import annotations

from dataclasses import dataclass, field

AUTO_MODEL = "auto"
SMALL_MODEL = "qwen2.5-coder:7b"
LARGE_MODEL = "qwen2.5-coder:14b"
LONG_STATEMENT_CHARACTERS = 2500
# The large model's measured advantage was largest on these (Scala: 6/35 vs 5/7 runs).
LARGE_MODEL_LANGUAGES = {"scala"}
LARGE_MODEL_MODES = {"http"}


@dataclass
class RouteEvent:
    model: str
    reason: str
    kind: str                  # "selected" or "escalated"
    attempt_number: int | None = None


@dataclass
class ModelRouter:
    small: object
    large: object
    active: object = None
    events: list[RouteEvent] = field(default_factory=list)
    failed_on_small: int = 0

    def __post_init__(self):
        if self.active is None:
            self.active = self.small        # analysis always runs on the cheaper model

    @property
    def model(self):
        return getattr(self.active, "model", None)

    @property
    def on_large(self):
        return self.active is self.large

    # ---------------------------------------------------------------- predict

    def start_task(self):
        """Forget the previous task's route; the next task starts on the faster model."""
        self.events = []
        self.failed_on_small = 0
        self._switch(self.small)

    def choose(self, task_spec, *, language=None, execution_mode=None):
        """Pick the starting model for one coding task.

        One router serves every task of a benchmark run or API session, so each
        task starts from a clean state: an earlier task's escalation must not
        carry over (auto-03 ran 59 of 60 tasks on the large model that way)."""
        self.events = []
        self.failed_on_small = 0
        reasons = []
        difficulty = (getattr(task_spec, "difficulty", "") or "").lower()
        if difficulty == "hard":
            reasons.append("the task analysis rated it hard")
        if language in LARGE_MODEL_LANGUAGES:
            reasons.append(f"{language} tasks need the larger model more often")
        if execution_mode in LARGE_MODEL_MODES:
            reasons.append(f"{execution_mode} services have many interacting requirements")
        statement = getattr(task_spec, "problem_statement", "") or ""
        if len(statement) > LONG_STATEMENT_CHARACTERS:
            reasons.append("the statement is long")
        if reasons:
            self._switch(self.large)
            reason = "Started with the larger model because " + "; ".join(reasons) + "."
        else:
            self._switch(self.small)
            rated = f"rated {difficulty}" if difficulty else "not rated hard"
            reason = f"Started with the faster model: the task was {rated} and has no high-risk features."
        self.events.append(RouteEvent(self.model, reason, "selected"))
        return self.events[-1]

    # --------------------------------------------------------------- escalate

    @staticmethod
    def escalate_after(budget):
        """Failed small-model attempts allowed before switching (keeps at least one large attempt)."""
        if not budget or budget <= 1:
            return None
        return 1 if budget <= 3 else 2

    def record_failure(self, attempt_number, budget):
        """Call after a failed attempt. Returns the escalation event, if any."""
        if self.on_large:
            return None
        self.failed_on_small += 1
        limit = self.escalate_after(budget)
        if limit is None or self.failed_on_small < limit or attempt_number >= budget:
            return None
        self._switch(self.large)
        event = RouteEvent(self.model, f"Switched to the larger model after {self.failed_on_small} failed "
                                       f"attempt{'s' if self.failed_on_small != 1 else ''} with the faster model.",
                           "escalated", attempt_number + 1)
        self.events.append(event)
        return event

    def _switch(self, client):
        if client is self.active:
            return
        release = getattr(self.active, "release", None)
        if callable(release):
            release()                       # free memory before the other model loads
        self.active = client

    def summary(self):
        return [dict(kind=e.kind, model=e.model, reason=e.reason, attempt_number=e.attempt_number)
                for e in self.events]


def router_of(client):
    """The ModelRouter behind ``client``, also through wrappers (call counting,
    recording) that forward attribute access; None for a single-model client."""
    try:
        router = getattr(client, "router", None)
    except Exception:  # noqa: BLE001 - a wrapper without the attribute
        return None
    return router if isinstance(router, ModelRouter) else None


class RoutedClient:
    """Looks like one model client; forwards every call to the router's active model.

    The solve loop, recording and call counting wrap this object unchanged, so a
    switch takes effect for the next generation or repair request."""

    def __init__(self, router: ModelRouter):
        object.__setattr__(self, "router", router)

    def __setattr__(self, name, value):
        # Settings such as generation_options or keep_loaded apply to both models.
        for client in (self.router.small, self.router.large):
            setattr(client, name, value)

    @property
    def model(self):
        return self.router.model

    def for_tests(self):
        # Test construction stays on the faster model with bounded output settings.
        small = self.router.small
        return small.for_tests() if callable(getattr(small, "for_tests", None)) else small

    def __getattr__(self, name):
        return getattr(self.router.active, name)
